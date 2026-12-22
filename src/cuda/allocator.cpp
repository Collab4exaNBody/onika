/*
Licensed to the Apache Software Foundation (ASF) under one
or more contributor license agreements.  See the NOTICE file
distributed with this work for additional information
regarding copyright ownership.  The ASF licenses this file
to you under the Apache License, Version 2.0 (the
"License"); you may not use this file except in compliance
with the License.  You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.
*/
#include <cstdlib>
#include <iostream>

#ifdef ONIKA_CUDA_VERSION
#include <onika/cuda/cuda_context.h>
#include <onika/cuda/cuda_error.h>
#endif

#include <onika/memory/allocator.h>
#include <onika/debug.h>

#include <cstring>

#ifdef ONIKA_HIP_VERSION
#include <mutex>
#include <vector>
#include <unordered_map>
#include <algorithm>
#endif

namespace onika
{
  namespace memory
  {

#   ifdef ONIKA_HIP_VERSION
    /*
      Placement of managed (hipMallocManaged) memory on HIP devices. ONIKA_HIP_MANAGED_PLACEMENT selects one of :

      pool (default) : managed blocks are carved out of a few large managed arenas whose preferred location is the
        host, and recycled through per size free lists. Nothing migrates : what the host writes stays in host memory
        and kernels access it in place. Compared to one hipMallocManaged per block, the driver handles a few address
        ranges instead of one per grid cell (a unified memory operation costs 0.2 to 0.4 ms per range), and a block
        that is released and allocated again does not go through the driver at all.
      host : one hipMallocManaged per block, preferred location host.
      migration : one hipMallocManaged per block, runtime default (page fault driven migration both ways).
        ONIKA_HIP_MANAGED_MIGRATION=1 is kept as a synonym.

      ONIKA_HIP_MANAGED_ARENA_MB (default 256) and ONIKA_HIP_MANAGED_POOL_MAX_KB (default 4096, largest pooled block)
      tune the pool. Larger blocks get their own hipMallocManaged, with the same advice.
      ONIKA_HIP_MANAGED_POOL_ZERO=1 zero fills recycled blocks (fresh ones always are).
    */
    namespace
    {
      enum class HipManagedPlacement { POOL , HOST , MIGRATION };

      inline bool env_is_set_true(const char* name)
      {
        const char* e = std::getenv(name);
        return e != nullptr && e[0] != '\0' && e[0] != '0';
      }

      inline size_t env_size(const char* name, size_t dflt)
      {
        const char* e = std::getenv(name);
        if( e == nullptr || e[0] == '\0' ) return dflt;
        char* endp = nullptr;
        const unsigned long long v = std::strtoull( e , &endp , 10 );
        return ( endp == e || v == 0 ) ? dflt : static_cast<size_t>(v);
      }

      inline HipManagedPlacement hip_managed_placement()
      {
        static const HipManagedPlacement s_placement = []() -> HipManagedPlacement {
            const char* e = std::getenv("ONIKA_HIP_MANAGED_PLACEMENT");
            if( e != nullptr && e[0] != '\0' )
            {
              if( std::strcmp(e,"pool") == 0 ) return HipManagedPlacement::POOL;
              if( std::strcmp(e,"host") == 0 ) return HipManagedPlacement::HOST;
              if( std::strcmp(e,"migration") == 0 ) return HipManagedPlacement::MIGRATION;
              std::cerr << "ONIKA_HIP_MANAGED_PLACEMENT=" << e << " is not one of pool, host, migration" << std::endl;
              std::abort();
            }
            if( env_is_set_true("ONIKA_HIP_MANAGED_MIGRATION") ) return HipManagedPlacement::MIGRATION;
            return HipManagedPlacement::POOL;
          }();
        return s_placement;
      }

      inline void hip_managed_advise(void* ptr, size_t sz, bool host_preferred)
      {
        int dev = 0; (void) hipGetDevice(&dev);
        (void) hipMemAdvise( ptr, sz, hipMemAdviseSetCoarseGrain, dev );
        if( host_preferred ) { (void) hipMemAdvise( ptr, sz, hipMemAdviseSetPreferredLocation, hipCpuDeviceId ); }
      }

      struct HipManagedPool
      {
        // Pooled blocks start on a page and span whole pages, as blocks obtained from hipMallocManaged do : two blocks
        // never share a page.
        static inline constexpr size_t PAGE = 4096;

        struct Arena { uint8_t* base = nullptr; size_t capacity = 0; size_t used = 0; };

        std::mutex m_mutex;
        std::vector<Arena> m_arenas;                                 // sorted by base address
        ssize_t m_current = -1;                                      // arena new blocks are carved from
        std::unordered_map< size_t , std::vector<void*> > m_free;    // released blocks, by block size
        std::unordered_map< void* , size_t > m_large;                // blocks that have their own hipMallocManaged
        size_t m_arena_size = 0;
        size_t m_pool_max = 0;
        bool m_zero = false;

        HipManagedPool()
        {
          m_arena_size = ( ( env_size("ONIKA_HIP_MANAGED_ARENA_MB",256) << 20 ) / PAGE ) * PAGE;
          m_pool_max = std::min( env_size("ONIKA_HIP_MANAGED_POOL_MAX_KB",4096) << 10 , m_arena_size / 4 );
          m_zero = env_is_set_true("ONIKA_HIP_MANAGED_POOL_ZERO");
        }

        // block size served for a request of n bytes : whole pages, 8 sizes per power of two above 8 pages
        static inline size_t block_size(size_t n)
        {
          if( n < PAGE ) n = PAGE;
          size_t step = PAGE;
          if( n > 8 * PAGE )
          {
            const int b = 63 - __builtin_clzll( static_cast<unsigned long long>( n - 1 ) ); // 2^b < n <= 2^(b+1)
            step = size_t(1) << ( b - 3 );
          }
          return ( ( n + step - 1 ) / step ) * step;
        }

        inline ssize_t find_arena(const void* ptr) const
        {
          const uint8_t* p = reinterpret_cast<const uint8_t*>(ptr);
          size_t lo = 0 , hi = m_arenas.size();
          while( lo < hi )
          {
            const size_t mid = ( lo + hi ) / 2;
            if( p < m_arenas[mid].base ) hi = mid;
            else if( p >= m_arenas[mid].base + m_arenas[mid].capacity ) lo = mid + 1;
            else return static_cast<ssize_t>(mid);
          }
          return -1;
        }

        inline void* allocate_large(size_t n)
        {
          void* ptr = nullptr;
          ONIKA_CU_CHECK_ERRORS( ONIKA_CU_MALLOC_MANAGED( &ptr, n ) );
          if( ptr == nullptr ) return nullptr;
          hip_managed_advise( ptr , n , true );
          std::lock_guard<std::mutex> lock(m_mutex);
          m_large[ptr] = n;
          return ptr;
        }

        // n : requested bytes, trailer included
        inline void* allocate(size_t n, size_t a)
        {
          if( a > PAGE ) return allocate_large(n);
          const size_t bsize = block_size(n);
          if( bsize > m_pool_max ) return allocate_large(n);

          void* recycled = nullptr;
          {
            std::lock_guard<std::mutex> lock(m_mutex);
            auto & fl = m_free[bsize];
            if( ! fl.empty() ) { recycled = fl.back(); fl.pop_back(); }
          }
          if( recycled != nullptr )
          {
            // unlike a block fresh from hipMallocManaged, a recycled block is not zero filled, unless asked for
            if( m_zero ) std::memset( recycled , 0 , n );
            return recycled;
          }

          std::lock_guard<std::mutex> lock(m_mutex);
          if( m_current >= 0 )
          {
            Arena & ar = m_arenas[m_current];
            if( ar.used + bsize <= ar.capacity )
            {
              void* ptr = ar.base + ar.used;
              ar.used += bsize;
              return ptr;
            }
          }
          void* base = nullptr;
          ONIKA_CU_CHECK_ERRORS( ONIKA_CU_MALLOC_MANAGED( &base, m_arena_size ) );
          if( base == nullptr ) return nullptr;
          if( ( ( reinterpret_cast<uint8_t*>(base) - (uint8_t*)nullptr ) % PAGE ) != 0 )
          {
            std::cerr << "hipMallocManaged returned an arena that is not aligned on a page boundary" << std::endl;
            std::abort();
          }
          hip_managed_advise( base , m_arena_size , true );
          Arena ar { reinterpret_cast<uint8_t*>(base) , m_arena_size , bsize };
          auto it = std::lower_bound( m_arenas.begin() , m_arenas.end() , ar , [](const Arena& x, const Arena& y)->bool { return x.base < y.base; } );
          m_current = it - m_arenas.begin();
          m_arenas.insert( it , ar );
          return base;
        }

        // n : requested bytes, trailer included
        inline void deallocate(void* ptr, size_t n)
        {
          {
            std::lock_guard<std::mutex> lock(m_mutex);
            if( find_arena(ptr) >= 0 )
            {
              m_free[ block_size(n) ].push_back( ptr );
              return;
            }
            m_large.erase( ptr );
          }
          ONIKA_CU_CHECK_ERRORS( ONIKA_CU_FREE(ptr) );
        }
      };

      inline HipManagedPool & hip_managed_pool()
      {
        // never destroyed : blocks may be released by static destructors, after the device has been finalized
        static HipManagedPool * s_pool = new HipManagedPool();
        return *s_pool;
      }
    }
#   endif

#   ifdef ONIKA_CUDA_VERSION
    bool GenericHostAllocator::s_enable_cuda = true;
    bool GenericHostAllocator::cuda_enabled()
    {
      return s_enable_cuda;
    }
    void GenericHostAllocator::set_cuda_enabled(bool yn)
    {
      s_enable_cuda = yn;
    }
#   endif

    bool GenericHostAllocator::s_unified_memory = false;
    bool GenericHostAllocator::unified_memory() { return s_unified_memory; }
    void GenericHostAllocator::set_unified_memory(bool yn) { s_unified_memory = yn; }

    bool GenericHostAllocator::s_enable_debug_log = false;
    void GenericHostAllocator::set_debug_log(bool b) { s_enable_debug_log = b; }

    bool GenericHostAllocator::operator == (const GenericHostAllocator& other) const
    {
      return m_alloc_policy == other.m_alloc_policy;
    }
    
    HostAllocationPolicy GenericHostAllocator::get_policy() const
    {
      if( ! cuda_enabled() ) return HostAllocationPolicy::MALLOC;
      if( m_alloc_policy == HostAllocationPolicy::CUDA_HOST && s_unified_memory ) return HostAllocationPolicy::UNIFIED_HOST;
      return m_alloc_policy;
    }

    bool GenericHostAllocator::allocates_gpu_addressable() const
    {
      const auto pol = get_policy();
      return pol == HostAllocationPolicy::CUDA_HOST || pol == HostAllocationPolicy::UNIFIED_HOST;
    }
    
    void GenericHostAllocator::set_gpu_addressable_allocation(bool yn )
    {
      m_alloc_policy = ( yn ? HostAllocationPolicy::CUDA_HOST : HostAllocationPolicy::MALLOC );
    }


    MemoryChunkInfo GenericHostAllocator::memory_info( void* ptr , size_t s ) const
    {
      MemoryChunkInfo info;
      info.alloc_base = ptr;
      info.alloc_size = * reinterpret_cast<size_t*>( reinterpret_cast<uint8_t*>(ptr) + s );
      if( s != info.alloc_size )
      {
        std::cerr<<"Corrupted allocation trailer ("<<s<<"!="<<info.alloc_size<<")\n"<<std::flush;
        std::abort();
      }
      info.alloc_flags = * reinterpret_cast<uint32_t*>( reinterpret_cast<uint8_t*>(ptr) + s + sizeof(size_t) );

      auto mem_type = info.mem_type();
      unsigned int a = info.alignment();
      unsigned int a2=1; while(a2<a) a2*=2;
      bool flags_ok = ( mem_type==HostAllocationPolicy::CUDA_HOST || mem_type==HostAllocationPolicy::MALLOC
                     || mem_type==HostAllocationPolicy::UNIFIED_HOST ) && (a2==a) ;
      if( ! flags_ok )
      {
        std::cerr<<"GenericHostAllocator: memory chunk corrupted\n"<<std::flush;
        std::abort();
      }

      return info;
    }

    bool GenericHostAllocator::is_gpu_addressable( void* ptr , size_t s ) const
    {
      if( ptr == nullptr ) { return true; }
      auto mem_type = memory_info(ptr,s).mem_type();
      return ( mem_type == HostAllocationPolicy::CUDA_HOST || mem_type == HostAllocationPolicy::UNIFIED_HOST );
    }

    void GenericHostAllocator::deallocate( void* ptr , size_t s ) const
    {
      if( ptr == nullptr )
      {
        assert( s == 0 );
        return;
      }
      assert( s > 0 );
      
      // general case, allocated size is known
      auto info = memory_info(ptr,s);
      switch( info.mem_type() )
      {
        case HostAllocationPolicy::MALLOC :
          if( s_enable_debug_log ) { _Pragma("omp critical(dbg_mesg)") std::cout<<"MALLOC: free "<<info.size()<<" bytes @"<<info.base_ptr()<<" align="<<info.alignment()<<std::endl; }
          free(info.alloc_base);
          break;
        case HostAllocationPolicy::UNIFIED_HOST :
          if( s_enable_debug_log ) { _Pragma("omp critical(dbg_mesg)") std::cout<<"UNIFIED: free "<<info.size()<<" bytes @"<<info.base_ptr()<<" align="<<info.alignment()<<std::endl; }
          free(info.alloc_base);
          break;
        case HostAllocationPolicy::CUDA_HOST :
          if( s_enable_debug_log ) { _Pragma("omp critical(dbg_mesg)") std::cout<<"CUDA: free "<<info.size()<<" bytes @"<<info.base_ptr()<<" align="<<info.alignment()<<std::endl; }
#         if defined(ONIKA_HIP_VERSION)
          if( hip_managed_placement() == HipManagedPlacement::POOL ) { hip_managed_pool().deallocate( info.alloc_base , s + add_info_size ); }
          else { ONIKA_CU_CHECK_ERRORS( ONIKA_CU_FREE(info.alloc_base) ); }
#         elif defined(ONIKA_CUDA_VERSION)
          ONIKA_CU_CHECK_ERRORS( ONIKA_CU_FREE(info.alloc_base) );
#         else
          std::cerr << "Free memory with type CUDA_HOST but cuda is not available" << std::endl;
          std::abort();
#         endif
          break;
        default:
          std::cerr << "Corrupted memory flags (mem_type="<<(int)info.mem_type()<<")"<< std::endl;
          std::abort();
          break;
      }      
    }
  
    void* GenericHostAllocator::allocate(size_t s, size_t a) const
    {
      void* ptr = nullptr;
      auto alloc_pol = get_policy();
      switch( alloc_pol )
      {
        case HostAllocationPolicy::MALLOC :
        case HostAllocationPolicy::UNIFIED_HOST : // GPU-addressable on unified-memory GPUs only, see set_unified_memory
        {
          a = std::max( a , sizeof(void*) ); // this is required by posix_memalign.
          int r = posix_memalign( &ptr, a, s + add_info_size );
          if( r != 0 ) { std::cerr<<"Allocation failed. aborting.\n"; std::abort(); }
          if( s_enable_debug_log ) { _Pragma("omp critical(dbg_mesg)") std::cout<<(alloc_pol==HostAllocationPolicy::MALLOC?"MALLOC":"UNIFIED")<<": alloc "<<s + add_info_size<<" ("<<s<<"+"<<add_info_size<<") bytes @"<<ptr<< " , align="<<a<<std::endl; }
        }
        break;

        case HostAllocationPolicy::CUDA_HOST :
        {
#         if defined(ONIKA_CUDA_VERSION)
          ptr = nullptr;
#         ifdef ONIKA_HIP_VERSION
          const auto placement = hip_managed_placement();
          if( placement == HipManagedPlacement::POOL )
          {
            ptr = hip_managed_pool().allocate( s + add_info_size , a );
          }
          else
          {
            ONIKA_CU_CHECK_ERRORS( ONIKA_CU_MALLOC_MANAGED( &ptr, s + add_info_size ) );
            // host : keep managed blocks in host memory, the GPU maps them instead of migrating them into device memory.
            // migration : runtime default, every block a kernel touches is migrated page fault by page fault to the
            // device, and back again as soon as a host operator touches it.
            hip_managed_advise( ptr , s + add_info_size , placement == HipManagedPlacement::HOST );
          }
#         else
          ONIKA_CU_CHECK_ERRORS( ONIKA_CU_MALLOC_MANAGED( &ptr, s + add_info_size ) );
#         endif
          auto pa = reinterpret_cast<uint8_t*>(ptr) - (uint8_t*)nullptr;
          if( ( pa % a ) != 0 )
          {
            std::cerr << "cudaMallocManaged returned a pointer that is not aligned on a "<<a<<" bytes boundary"<<std::endl;
            std::abort();
          }
          if( s_enable_debug_log ) { _Pragma("omp critical(dbg_mesg)") std::cout<<"CUDA: alloc "<<s + add_info_size<<" ("<<s<<"+"<<add_info_size<<") bytes @"<<ptr<< " , align="<<a<<std::endl; }
          // lout << "cudaMallocManaged("<<s<<","<<a<<") -> @"<<ptr<<std::endl;
#         else
          std::cerr << "Cuda is disabled, no support for CUDA_HOST allocation policy"<<std::endl;
          ptr = nullptr;
          std::abort();
#         endif
        }
        break;
        
        default:
        {
          std::cerr << "Corrupted allocation flag (unknown value "<<static_cast<uint32_t>(alloc_pol)<<")"<<std::endl;
          std::abort();
        }
        break;
      }

      if( s>0 && ptr==nullptr )
      {
        std::cerr<< "onika::memory::GenericHostAllocator::allocate("<<s<<","<<a<<") : Allocation failed (cuda_enabled="<<std::boolalpha<<cuda_enabled()<<")"<<std::endl<<std::flush;
        std::abort();
      }

#     ifdef ONIKA_MEMORY_ZERO_ALLOC
      if( s_enable_debug_log ) { _Pragma("omp critical(dbg_mesg)") std::cout<<"zero "<<s + add_info_size<<" ("<<s<<"+"<<add_info_size<<") bytes @" << ptr << std::endl; }
      if( ptr != nullptr ) { std::memset( ptr , 0 , s + add_info_size ); }
#     endif

      // final check of memory chunk with verification flags and size markers
      uint32_t alloc_flags = static_cast<uint32_t>(alloc_pol) | ( static_cast<uint32_t>(a) << 8 );
      * reinterpret_cast<size_t*>( reinterpret_cast<uint8_t*>(ptr) + s ) = s;
      * reinterpret_cast<uint32_t*>( reinterpret_cast<uint8_t*>(ptr) + s + sizeof(size_t) ) = alloc_flags;
      const auto minfo = memory_info(ptr,s);
      if( minfo.alloc_size != s || minfo.alloc_flags != alloc_flags )
      {
        std::cerr<< "onika::memory::GenericHostAllocator::allocate("<<s<<","<<a<<") : Inernal error : created memory block is corrupted : alloc_size "<<minfo.alloc_size<<"/"<<s<<" , alloc_flags "<<minfo.alloc_flags<<"/"<<alloc_flags<<std::endl;
        std::abort();
      }
      
      return ptr;
    }


  }
}

