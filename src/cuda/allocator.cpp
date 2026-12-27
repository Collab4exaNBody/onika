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
#include <cstdint>
#include <iostream>
#include <string>

#ifdef ONIKA_CUDA_VERSION
#include <onika/cuda/cuda_context.h>
#include <onika/cuda/cuda_error.h>
#endif

#include <onika/memory/allocator.h>
#include <onika/memory/device_mirror.h>
#include <onika/debug.h>

#include <cstring>

#ifdef ONIKA_HIP_VERSION
#include <mutex>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <functional>
#include <chrono>
#include <execinfo.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <sys/mman.h>
#include <thread>
#elif defined(ONIKA_CUDA_VERSION)
#include <mutex>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <atomic>
#endif

namespace onika
{
  namespace memory
  {
    static thread_local bool tl_managed_own_range = false;
    ManagedOwnRangeScope::ManagedOwnRangeScope() : m_previous( tl_managed_own_range ) { tl_managed_own_range = true; }
    ManagedOwnRangeScope::~ManagedOwnRangeScope() { tl_managed_own_range = m_previous; }
    bool ManagedOwnRangeScope::active() { return tl_managed_own_range; }

#   ifdef ONIKA_HIP_VERSION
    /*
      Placement of managed (hipMallocManaged) memory on HIP devices, chosen by GenericHostAllocator::set_gpu_memory_mode
      (STANDARD : migration, POOL and MIRROR : pool). ONIKA_HIP_MANAGED_PLACEMENT has priority over it, one of :

      pool : managed blocks are carved out of a few large managed arenas whose preferred location is the
        host, and recycled through per size free lists. Nothing migrates : what the host writes stays in host memory
        and kernels access it in place. Compared to one hipMallocManaged per block, the driver handles a few address
        ranges instead of one per grid cell (a unified memory operation costs 0.2 to 0.4 ms per range), and a block
        that is released and allocated again does not go through the driver at all.
      host : one hipMallocManaged per block, preferred location host.
      migration (default) : one hipMallocManaged per block, runtime default (page fault driven migration both ways).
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

      // true once the placement is fixed : blocks are released according to it, it cannot change afterwards
      std::atomic<bool> s_hip_placement_used { false };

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
            if( env_is_set_true("ONIKA_HIP_DEVICE_MIRROR") ) return HipManagedPlacement::POOL;
            const auto mode = GenericHostAllocator::s_gpu_memory_mode;
            return ( mode == GpuMemoryMode::POOL || mode == GpuMemoryMode::MIRROR ) ? HipManagedPlacement::POOL : HipManagedPlacement::MIGRATION;
          }();
        s_hip_placement_used.store( true );
        return s_placement;
      }

      inline void hip_managed_advise(void* ptr, size_t sz, bool host_preferred)
      {
        int dev = 0; (void) hipGetDevice(&dev);
        (void) hipMemAdvise( ptr, sz, hipMemAdviseSetCoarseGrain, dev );
        if( host_preferred ) { (void) hipMemAdvise( ptr, sz, hipMemAdviseSetPreferredLocation, hipCpuDeviceId ); }
      }

      inline double mirror_now()
      {
        return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count();
      }

      struct HipManagedPool
      {
        // Pooled blocks start on a page and span whole pages, as blocks obtained from hipMallocManaged do : two blocks
        // never share a page. Blocks of the mirrored pool are packed instead (m_unit bytes granularity) : kernels use
        // their device counterpart, and the two sides are kept consistent with copies of the used part of the arenas,
        // which must then hold as little padding as possible (a grid cell is often much smaller than a page).
        static inline constexpr size_t PAGE = 4096;
        static inline constexpr size_t MIRROR_UNIT = 64;
        static inline constexpr size_t MIRROR_FIRST_ARENA_MB = 64;
        // The used part of an arena only grows, and holds the blocks that have been released since (the cells of the
        // whole system read by rank 0 before particles are distributed, the buffers a growing array leaves behind).
        // The mirrored pool counts the bytes of live blocks per chunk of an arena : only chunks that hold live blocks
        // are copied between the two sides, and an arena without any live block gives its device memory back.
        static inline constexpr size_t MIRROR_CHUNK = 65536;
        static inline constexpr size_t MIRROR_RUN_GAP = 3;           // chunks without live blocks a copy may span

        struct Arena
        {
          uint8_t* base = nullptr; size_t capacity = 0; size_t used = 0; uint8_t* dev = nullptr;
          size_t live_bytes = 0;                                     // mirrored pool : bytes of live blocks
          std::vector<uint32_t> live;                                // same, per chunk of MIRROR_CHUNK bytes
        };
        struct Large { size_t size = 0; uint8_t* dev = nullptr; };

        std::mutex m_mutex;
        std::vector<Arena> m_arenas;                                 // sorted by base address
        ssize_t m_current = -1;                                      // arena new blocks are carved from
        std::unordered_map< size_t , std::vector<void*> > m_free;    // released blocks, by block size
        std::unordered_map< void* , Large > m_large;                 // blocks that have their own hipMallocManaged
        size_t m_arena_size = 0;
        size_t m_pool_max = 0;
        bool m_zero = false;
        const bool m_mirror = false;                                 // blocks have a device memory counterpart (see device_mirror.h)
        size_t m_unit = PAGE;                                        // block size and alignment granularity
        size_t m_first_arena = 0;                                    // mirrored pool : size of the first arena, the next ones double up to m_arena_size
        bool m_live_only = false;                                    // mirrored pool : copy live chunks only, release the device side of dead arenas
        size_t m_test_whole_uploads = 0;                             // test hook, see begin_upload
        double m_t_arena = 0.0;                                      // time spent in the creation of arenas
        bool m_whole_now = false;

        HipManagedPool(bool mirror = false) : m_mirror(mirror)
        {
          m_arena_size = ( ( env_size("ONIKA_HIP_MANAGED_ARENA_MB",256) << 20 ) / PAGE ) * PAGE;
          m_pool_max = std::min( env_size("ONIKA_HIP_MANAGED_POOL_MAX_KB",4096) << 10 , m_arena_size / 4 );
          m_zero = env_is_set_true("ONIKA_HIP_MANAGED_POOL_ZERO");
          if( m_mirror )
          {
            // ONIKA_HIP_DEVICE_MIRROR_BLOCK_BYTES=4096 gives back page granular blocks
            const size_t u = env_size("ONIKA_HIP_DEVICE_MIRROR_BLOCK_BYTES",MIRROR_UNIT);
            m_unit = MIRROR_UNIT;
            while( m_unit < u && m_unit < PAGE ) m_unit *= 2;
            // every arena has a device counterpart of the same size : start small and double, so that a small problem
            // does not hold a full size arena of device memory. ONIKA_HIP_DEVICE_MIRROR_FIRST_ARENA_MB=256 gives back equal arenas
            m_first_arena = ( ( env_size("ONIKA_HIP_DEVICE_MIRROR_FIRST_ARENA_MB",MIRROR_FIRST_ARENA_MB) << 20 ) / PAGE ) * PAGE;
            m_first_arena = std::min( std::max( m_first_arena , 4 * m_pool_max ) , m_arena_size );
            // ONIKA_HIP_DEVICE_MIRROR_LIVE_ONLY=0 gives back copies of the whole used part of every arena
            { const char* lo = std::getenv("ONIKA_HIP_DEVICE_MIRROR_LIVE_ONLY"); m_live_only = ! ( lo != nullptr && lo[0] == '0' ); }
            m_test_whole_uploads = env_size("ONIKA_HIP_DEVICE_MIRROR_TEST_WHOLE_UPLOADS",0);
            // experiments on the cost of the first touch of the host pages of an arena, all off by default
          }
        }

        // block size served for a request of n bytes : whole units (pages, unless mirrored), 8 sizes per power of two above 8 units
        inline size_t block_size(size_t n) const
        {
          if( n < m_unit ) n = m_unit;
          size_t step = m_unit;
          if( n > 8 * m_unit )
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

        inline bool in_arena(const void* ptr)
        {
          std::lock_guard<std::mutex> lock(m_mutex);
          return find_arena(ptr) >= 0;
        }

        // a block of an arena becomes live (add) or is released. mutex held.
        inline void account(Arena & ar, const void* ptr, size_t bsize, bool add)
        {
          if( ! m_mirror ) return;
          if( ar.live.empty() ) ar.live.assign( ( ar.capacity + MIRROR_CHUNK - 1 ) / MIRROR_CHUNK , 0 );
          size_t off = reinterpret_cast<const uint8_t*>(ptr) - ar.base;
          const size_t end = off + bsize;
          while( off < end )
          {
            const size_t c = off / MIRROR_CHUNK;
            const size_t n = std::min( end , ( c + 1 ) * MIRROR_CHUNK ) - off;
            if( add ) ar.live[c] += n;
            else if( ar.live[c] >= n ) ar.live[c] -= n;
            else { ar.live[c] = 0; m_live_only = false; } // released with another size than allocated : counts cannot be trusted anymore
            off += n;
          }
          if( add ) ar.live_bytes += bsize;
          else ar.live_bytes -= std::min( ar.live_bytes , bsize );
        }

        inline void* allocate_large(size_t n)
        {
          void* ptr = nullptr;
          ONIKA_CU_CHECK_ERRORS( ONIKA_CU_MALLOC_MANAGED( &ptr, n ) );
          if( ptr == nullptr ) return nullptr;
          hip_managed_advise( ptr , n , true );
          std::lock_guard<std::mutex> lock(m_mutex);
          m_large[ptr] = Large{ n , nullptr };
          return ptr;
        }

        // n : requested bytes, trailer included
        inline void* allocate(size_t n, size_t a)
        {
          // the block and its trailer are written by the host
          if( m_mirror ) DeviceMirror::host_write();
          if( a > PAGE || ManagedOwnRangeScope::active() ) return allocate_large(n);
          if( a == 0 ) a = 1;
          const size_t bsize = block_size(n);
          if( bsize > m_pool_max ) return allocate_large(n);

          void* recycled = nullptr;
          {
            std::lock_guard<std::mutex> lock(m_mutex);
            auto & fl = m_free[bsize];
            if( m_mirror )
            {
              // lowest address first : live blocks gather in the arenas with the lowest addresses, and what the pool
              // held at its peak (rank 0 reads the whole system before it is distributed) ends up in arenas
              // without any live block, which need no device memory and no copy
              if( ! fl.empty() && ( ( reinterpret_cast<uint8_t*>(fl.front()) - (uint8_t*)nullptr ) % a ) == 0 )
              {
                std::pop_heap( fl.begin() , fl.end() , std::greater<void*>() );
                recycled = fl.back();
                fl.pop_back();
              }
            }
            // blocks are aligned on a unit at least, a block released by a request with a smaller alignment may not fit
            else for(size_t i=fl.size() , tries=0 ; i>0 && tries<8 && recycled==nullptr ; i-- , tries++)
            {
              if( ( ( reinterpret_cast<uint8_t*>(fl[i-1]) - (uint8_t*)nullptr ) % a ) == 0 )
              {
                recycled = fl[i-1];
                fl[i-1] = fl.back();
                fl.pop_back();
              }
            }
            if( recycled != nullptr && m_mirror ) account( m_arenas[ find_arena(recycled) ] , recycled , bsize , true );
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
            const size_t al = std::max( a , m_unit );
            const size_t off = ( ( ar.used + al - 1 ) / al ) * al;
            if( off + bsize <= ar.capacity )
            {
              void* ptr = ar.base + off;
              ar.used = off + bsize;
              account( ar , ptr , bsize , true );
              return ptr;
            }
          }
          size_t arena_size = m_arena_size;
          if( m_mirror )
          {
            arena_size = m_first_arena;
            for(size_t i=0 ; i<m_arenas.size() && arena_size<m_arena_size ; i++) arena_size *= 2;
            arena_size = std::min( arena_size , m_arena_size );
          }
          void* base = nullptr;
          const double t_arena0 = mirror_now();
          ONIKA_CU_CHECK_ERRORS( ONIKA_CU_MALLOC_MANAGED( &base, arena_size ) );
          if( base == nullptr ) return nullptr;
          if( ( ( reinterpret_cast<uint8_t*>(base) - (uint8_t*)nullptr ) % PAGE ) != 0 )
          {
            std::cerr << "hipMallocManaged returned an arena that is not aligned on a page boundary" << std::endl;
            std::abort();
          }
          hip_managed_advise( base , arena_size , true );
          m_t_arena += mirror_now() - t_arena0;
          Arena ar { reinterpret_cast<uint8_t*>(base) , arena_size , bsize };
          account( ar , base , bsize , true );
          auto it = std::lower_bound( m_arenas.begin() , m_arenas.end() , ar , [](const Arena& x, const Arena& y)->bool { return x.base < y.base; } );
          m_current = it - m_arenas.begin();
          m_arenas.insert( it , std::move(ar) );
          return base;
        }

        // n : requested bytes, trailer included
        inline void deallocate(void* ptr, size_t n)
        {
          // device images made of pointers to this block become invalid
          if( m_mirror ) DeviceMirror::host_write();
          uint8_t* dev = nullptr;
          {
            std::lock_guard<std::mutex> lock(m_mutex);
            const ssize_t ai = find_arena(ptr);
            if( ai >= 0 )
            {
              const size_t bsize = block_size(n);
              account( m_arenas[ai] , ptr , bsize , false );
              auto & fl = m_free[ bsize ];
              fl.push_back( ptr );
              if( m_mirror ) std::push_heap( fl.begin() , fl.end() , std::greater<void*>() );
              return;
            }
            auto it = m_large.find( ptr );
            if( it != m_large.end() ) { dev = it->second.dev; m_large.erase( it ); }
          }
          if( dev != nullptr ) { (void) hipFree( dev ); }
          ONIKA_CU_CHECK_ERRORS( ONIKA_CU_FREE(ptr) );
        }

        // calls f( host base , bytes in use , capacity , device base reference ) for every arena and large block
        template<class FuncT>
        inline void for_each_range(FuncT f)
        {
          std::lock_guard<std::mutex> lock(m_mutex);
          for(auto & ar : m_arenas) { f( ar.base , ar.used , ar.capacity , ar.dev ); }
          for(auto & lb : m_large) { f( reinterpret_cast<uint8_t*>(lb.first) , lb.second.size , lb.second.size , lb.second.dev ); }
        }

        // Test hook : the first ONIKA_HIP_DEVICE_MIRROR_TEST_WHOLE_UPLOADS uploads handle every arena as a whole, as if
        // all its blocks were live. The upload that follows finds the arenas that were given device memory, were
        // copied, and hold no live block : it exercises the release of their device memory in any run (rank 0 holds
        // such arenas after it has read the whole system). n_done : uploads made so far.
        inline void begin_upload(size_t n_done)
        {
          std::lock_guard<std::mutex> lock(m_mutex);
          m_whole_now = ( n_done < m_test_whole_uploads );
        }
        inline bool live_only() const { return m_live_only && ! m_whole_now; }

        inline void arena_stats(char* line, size_t n)
        {
          std::lock_guard<std::mutex> lock(m_mutex);
          std::snprintf( line , n , "%zu arenas of managed memory created in %.1f ms" , m_arenas.size() , m_t_arena*1e3 );
        }

        // calls f( capacity , holds live blocks , device base reference ) for every arena and large block
        template<class FuncT>
        inline void for_each_device_side(FuncT f)
        {
          std::lock_guard<std::mutex> lock(m_mutex);
          for(auto & ar : m_arenas) { f( ar.capacity , ar.used > 0 && ( ! live_only() || ar.live_bytes > 0 ) , ar.dev ); }
          for(auto & lb : m_large) { f( lb.second.size , true , lb.second.dev ); }
        }

        // calls f( host , bytes , device ) for the parts of the arenas that hold live blocks, and for every large block,
        // that have a device counterpart. The set of parts only changes with allocate and deallocate, which both
        // make the host side the newer one first : a download, a check and the upload before them see the same set.
        template<class FuncT>
        inline void for_each_live_run(FuncT f)
        {
          std::lock_guard<std::mutex> lock(m_mutex);
          for(auto & ar : m_arenas)
          {
            if( ar.dev == nullptr || ar.used == 0 ) continue;
            if( ! live_only() || ar.live.empty() ) { f( ar.base , ar.used , ar.dev ); continue; }
            const size_t n = ( ar.used + MIRROR_CHUNK - 1 ) / MIRROR_CHUNK;
            auto emit = [&](size_t b, size_t e)
              {
                const size_t off = b * MIRROR_CHUNK , end = std::min( ( e + 1 ) * MIRROR_CHUNK , ar.used );
                f( ar.base + off , end - off , ar.dev + off );
              };
            bool open = false;
            size_t rb = 0 , re = 0;
            for(size_t c=0;c<n;c++)
            {
              if( ar.live[c] == 0 ) continue;
              if( ! open ) { rb = c; open = true; }
              else if( c - re > MIRROR_RUN_GAP + 1 ) { emit( rb , re ); rb = c; }
              re = c;
            }
            if( open ) emit( rb , re );
          }
          for(auto & lb : m_large) { if( lb.second.dev != nullptr ) f( reinterpret_cast<uint8_t*>(lb.first) , lb.second.size , lb.second.dev ); }
        }

        inline size_t live_bytes()
        {
          std::lock_guard<std::mutex> lock(m_mutex);
          size_t n = 0;
          for(const auto & ar : m_arenas) n += m_mirror ? ar.live_bytes : ar.used;
          for(const auto & lb : m_large) n += lb.second.size;
          return n;
        }
      };

      inline HipManagedPool & hip_managed_pool()
      {
        // never destroyed : blocks may be released by static destructors, after the device has been finalized
        static HipManagedPool * s_pool = new HipManagedPool();
        return *s_pool;
      }

      // pool of the blocks that have a device memory counterpart
      inline HipManagedPool & hip_mirror_pool()
      {
        static HipManagedPool * s_pool = new HipManagedPool(true);
        return *s_pool;
      }

      // Copies between host memory and device memory, and HSA_XNACK.
      // With HSA_XNACK=1 the first hipMemcpy from or to a range of the arenas (managed memory) costs about 1 ms per MB
      // (MI355X, ROCm 7.2), 50 times the copy itself, and the first upload was spent there. With HSA_XNACK=0 or unset
      // this cost does not exist : a direct copy of 462 MB takes 27 ms the first time.
      // A copy through a small page-locked buffer runs at 20 GB/s from the first byte (10 GB/s from the device) in
      // both cases, a direct copy at 50 GB/s (25 to 40 from the device) once the first one is paid.
      // The copies of the arenas are therefore
      //   - direct when HSA_XNACK is 0 or not set,
      //   - through the buffer for the first 4 uploads, direct afterwards, when HSA_XNACK=1 : a short run never pays
      //     the first direct copy, a long run pays it once and gets the fastest copies.
      // ONIKA_HIP_DEVICE_MIRROR_STAGE_UPLOADS=N overrides this : through the buffer for the first N uploads, 0 = always.
      // DeviceBuffer uploads and the copies of the checks, whose host side is ordinary memory, always go through the
      // buffer. ONIKA_HIP_DEVICE_MIRROR_STAGE_MB sets its size (default 4), 0 makes every copy direct.
      struct MirrorStage
      {
        std::mutex mutex;
        uint8_t* buf = nullptr;
        size_t size = 0;
        bool init = false;
        size_t stage_uploads = 4;   // arena copies are direct from this upload on, 0 = never
        bool direct_from_start = false; // arena copies are always direct
        bool xnack = false;         // HSA_XNACK is set and not 0
        bool stage_uploads_set = false;
        bool arena_direct = false;
        size_t n_arena_direct = 0;
        size_t n_to_device = 0 , n_to_host = 0 , n_buffers = 0 , bytes_buffers = 0;
        double t_buffers = 0.0;
      };

      inline MirrorStage & mirror_stage()
      {
        static MirrorStage * s_stage = new MirrorStage();
        return *s_stage;
      }

      inline void mirror_stage_init(MirrorStage & st)
      {
        if( ! st.init )
        {
          st.init = true;
          { const char* x = std::getenv("HSA_XNACK"); st.xnack = ( x != nullptr && std::atoi(x) != 0 ); }
          st.stage_uploads = env_size("ONIKA_HIP_DEVICE_MIRROR_STAGE_UPLOADS",4);
          {
            const char* e = std::getenv("ONIKA_HIP_DEVICE_MIRROR_STAGE_UPLOADS");
            st.stage_uploads_set = ( e != nullptr && e[0] != '\0' );
            if( st.stage_uploads_set && e[0] == '0' ) st.stage_uploads = 0;
            if( ! st.stage_uploads_set && ! st.xnack ) st.direct_from_start = true;
          }
          st.arena_direct = st.direct_from_start;
          const char* e = std::getenv("ONIKA_HIP_DEVICE_MIRROR_STAGE_MB");
          const size_t sz = ( e != nullptr && e[0] == '0' ) ? 0 : ( env_size("ONIKA_HIP_DEVICE_MIRROR_STAGE_MB",4) << 20 );
          void* p = nullptr;
          if( sz > 0 && hipHostMalloc( &p , sz ) == hipSuccess && p != nullptr ) { st.buf = reinterpret_cast<uint8_t*>(p); st.size = sz; }
        }
      }

      // n_done : uploads made so far
      inline void mirror_stage_begin_upload(size_t n_done)
      {
        auto & st = mirror_stage();
        std::lock_guard<std::mutex> lock( st.mutex );
        mirror_stage_init( st );
        st.arena_direct = st.direct_from_start || ( st.stage_uploads > 0 && n_done >= st.stage_uploads );
      }

      // arena : the host side belongs to an arena of the mirrored pool
      inline hipError_t mirror_copy(void* dst, const void* src, size_t n, bool to_device, bool arena)
      {
        auto & st = mirror_stage();
        std::lock_guard<std::mutex> lock( st.mutex );
        mirror_stage_init( st );
        if( to_device ) ++ st.n_to_device; else ++ st.n_to_host;
        if( arena && st.arena_direct && st.buf != nullptr ) { ++ st.n_arena_direct; return hipMemcpy( dst , src , n , to_device ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost ); }
        if( st.buf == nullptr ) return hipMemcpy( dst , src , n , to_device ? hipMemcpyHostToDevice : hipMemcpyDeviceToHost );
        uint8_t* d = reinterpret_cast<uint8_t*>( dst );
        const uint8_t* s = reinterpret_cast<const uint8_t*>( src );
        for(size_t off=0 ; off<n ; off+=st.size)
        {
          const size_t len = std::min( st.size , n - off );
          hipError_t err = hipSuccess;
          if( to_device )
          {
            std::memcpy( st.buf , s + off , len );
            err = hipMemcpy( d + off , st.buf , len , hipMemcpyHostToDevice );
          }
          else
          {
            err = hipMemcpy( st.buf , s + off , len , hipMemcpyDeviceToHost );
            if( err == hipSuccess ) std::memcpy( d + off , st.buf , len );
          }
          if( err != hipSuccess ) return err;
        }
        return hipSuccess;
      }

      struct DeviceMirrorGlobals
      {
        std::mutex mutex;
        uint64_t generation = 0;
        bool enabled = false;
        bool check = false;
        bool stats = false;
        bool exiting = false;
        bool guard = false;
        size_t n_guard = 0 , guard_pages = 0;
        size_t trace = 0;
        size_t trace_skip = 0;
        size_t n_upload = 0 , n_download = 0 , n_check = 0;
        size_t n_check_upload = 0 , n_check_download = 0 , n_check_synced = 0 , n_resync = 0 , bytes_check = 0;
        double t_check = 0.0;
        size_t resync = 0;            // check mode : every resync-th device write acquisition goes through the host and back
        std::atomic<size_t> n_acquire_write { 0 };
        char corrupt_what = 0;        // test hook : 'u' device byte after an upload, 'd' host byte after a download
        size_t corrupt_at = 0;
        size_t bytes_upload = 0 , bytes_download = 0;
        double t_upload = 0.0 , t_download = 0.0;
        size_t n_dev_alloc = 0 , bytes_dev_alloc = 0 , bytes_first_upload = 0;
        size_t n_dev_free = 0 , bytes_dev_free = 0 , bytes_live_first_upload = 0 , bytes_live_last_upload = 0 , bytes_last_upload = 0;
        double t_dev_alloc = 0.0 , t_first_upload = 0.0;
        std::vector<uint8_t> scratch;
      };

      void device_mirror_at_exit();

      inline DeviceMirrorGlobals & device_mirror_globals()
      {
        static DeviceMirrorGlobals * s_g = []() -> DeviceMirrorGlobals* {
            auto * g = new DeviceMirrorGlobals();
            const char* e = std::getenv("ONIKA_HIP_DEVICE_MIRROR");
            const char* p = std::getenv("ONIKA_HIP_MANAGED_PLACEMENT");
            // ONIKA_HIP_MANAGED_PLACEMENT=pool alone means pool and mirror
            bool wanted = ( GenericHostAllocator::s_gpu_memory_mode == GpuMemoryMode::MIRROR ) || ( p != nullptr && p[0] != '\0' );
            if( e != nullptr && e[0] != '\0' ) wanted = ( e[0] != '0' );
            g->enabled = wanted && ( hip_managed_placement() == HipManagedPlacement::POOL );
            g->check = env_is_set_true("ONIKA_HIP_DEVICE_MIRROR_CHECK");
            { const char* ge = std::getenv("ONIKA_HIP_DEVICE_MIRROR_GUARD"); g->guard = g->check && ! ( ge != nullptr && ge[0] == '0' ); }
            g->stats = env_is_set_true("ONIKA_HIP_DEVICE_MIRROR_STATS") || env_is_set_true("ONIKA_HIP_DEVICE_MIRROR_VERBOSE");
            g->trace = env_size("ONIKA_HIP_DEVICE_MIRROR_TRACE",0);
            g->trace_skip = env_size("ONIKA_HIP_DEVICE_MIRROR_TRACE_SKIP",0);
            if( g->check ) g->resync = env_size("ONIKA_HIP_DEVICE_MIRROR_CHECK_RESYNC",0);
            {
              const char* c = std::getenv("ONIKA_HIP_DEVICE_MIRROR_TEST_CORRUPT");
              if( c != nullptr && ( c[0] == 'u' || c[0] == 'd' ) && std::atol(c+1) > 0 ) { g->corrupt_what = c[0]; g->corrupt_at = size_t( std::atol(c+1) ); }
            }
            if( g->enabled ) std::atexit( device_mirror_at_exit );
            return g;
          }();
        return *s_g;
      }

      inline void mirror_trace(DeviceMirrorGlobals & g, const char* what, int from_state)
      {
        if( g.trace == 0 ) return;
        if( g.trace_skip > 0 ) { -- g.trace_skip; return; }
        -- g.trace;
        void* frames[48];
        const int n = backtrace( frames , 48 );
        char head[160];
        const int len = std::snprintf( head , sizeof(head) , "==== onika device mirror [pid %d] : %s (state %d, generation %llu)\n" , int(getpid()) , what , from_state , (unsigned long long) g.generation );
        if( len > 0 ) { [[maybe_unused]] auto w = write( 2 , head , size_t(len) ); }
        backtrace_symbols_fd( frames , n , 2 );
      }

      inline bool mirror_cu_ok(DeviceMirrorGlobals & g, hipError_t err, const char* what)
      {
        if( err == hipSuccess ) return true;
        if( g.exiting ) return false; // the device may already be gone when the process exits
        std::cerr << "onika device mirror : " << what << " failed : " << hipGetErrorString(err) << std::endl;
        std::abort();
        return false;
      }

      /*
        Host access guard (check mode). While the device side is the only valid one, the host pages of the mirrored
        blocks are made inaccessible : host code that reads or writes them without going through host_read() /
        host_write() (a pointer kept across a kernel, an accessor that is not hooked) gets a SIGSEGV, reported here
        with the faulting address and a backtrace, instead of silently using stale data or losing its update at the
        next download. Access is restored before anything is copied back.
      */
      struct MirrorGuardRange { uint8_t* base; size_t size; };
      constexpr size_t MIRROR_GUARD_MAX_RANGES = 4096;
      MirrorGuardRange g_mirror_guard_ranges[MIRROR_GUARD_MAX_RANGES];
      std::atomic<size_t> g_mirror_guard_count { 0 };
      struct sigaction g_mirror_guard_previous;

      void mirror_guard_handler(int sig, siginfo_t* info, void*)
      {
        const uint8_t* a = reinterpret_cast<const uint8_t*>( info->si_addr );
        const size_t n = g_mirror_guard_count.load();
        for(size_t i=0;i<n;i++)
        {
          const MirrorGuardRange & r = g_mirror_guard_ranges[i];
          if( a >= r.base && a < r.base + r.size )
          {
            // several threads of a parallel region usually fault together : only the first one reports
            static std::atomic<int> reported { 0 };
            if( reported.exchange( 1 ) != 0 ) { for(;;) pause(); }
            char head[256];
            const int len = std::snprintf( head , sizeof(head) , "==== onika device mirror guard [pid %d] : host access to mirrored memory at %p (block #%zu, offset %zu) while the device side is newer : missing host_read() / host_write()\n"
                                         , int(getpid()) , (const void*) a , i , size_t( a - r.base ) );
            if( len > 0 ) { [[maybe_unused]] auto w = write( 2 , head , size_t(len) ); }
            void* frames[48];
            const int nf = backtrace( frames , 48 );
            backtrace_symbols_fd( frames , nf , 2 );
            std::signal( SIGABRT , SIG_DFL );
            std::abort();
          }
        }
        // not a guarded page : give the fault back to whoever handled it before (the faulting access is replayed)
        sigaction( sig , & g_mirror_guard_previous , nullptr );
      }

      // mutex held, host side just became stale
      inline void mirror_guard_protect(DeviceMirrorGlobals & g)
      {
        if( ! g.guard ) return;
        struct sigaction sa; std::memset( &sa , 0 , sizeof(sa) );
        sa.sa_sigaction = mirror_guard_handler;
        sa.sa_flags = SA_SIGINFO;
        sigemptyset( & sa.sa_mask );
        struct sigaction old; std::memset( &old , 0 , sizeof(old) );
        sigaction( SIGSEGV , &sa , &old );
        if( ! ( ( old.sa_flags & SA_SIGINFO ) && old.sa_sigaction == mirror_guard_handler ) ) g_mirror_guard_previous = old;
        const size_t page = static_cast<size_t>( sysconf(_SC_PAGESIZE) );
        size_t n = 0 , pages = 0;
        hip_mirror_pool().for_each_range( [&](uint8_t* host, size_t used, size_t, uint8_t* & dev)
          {
            if( dev == nullptr || used == 0 || ! g.guard ) return;
            // whole pages inside the block only
            const size_t h = static_cast<size_t>( host - (uint8_t*)nullptr );
            const size_t b = ( ( h + page - 1 ) / page ) * page;
            const size_t e = ( ( h + used ) / page ) * page;
            if( e <= b ) return;
            if( n >= MIRROR_GUARD_MAX_RANGES ) return;
            g_mirror_guard_ranges[n] = MirrorGuardRange{ host + ( b - h ) , e - b };
            g_mirror_guard_count.store( n + 1 );
            if( mprotect( host + ( b - h ) , e - b , PROT_NONE ) != 0 )
            {
              std::cerr << "onika device mirror guard : mprotect(" << (void*)( host + ( b - h ) ) << "," << ( e - b ) << ",PROT_NONE) failed : " << std::strerror(errno) << " : guard disabled" << std::endl;
              g.guard = false;
            }
            ++ n; pages += ( e - b ) / page;
          } );
        ++ g.n_guard;
        g.guard_pages = std::max( g.guard_pages , pages );
      }

      // mutex held, to be called before the host side is written or read by the mirror itself
      inline void mirror_guard_unprotect(DeviceMirrorGlobals &)
      {
        const size_t n = g_mirror_guard_count.load();
        for(size_t i=0;i<n;i++)
        {
          const MirrorGuardRange & r = g_mirror_guard_ranges[i];
          if( mprotect( r.base , r.size , PROT_READ | PROT_WRITE ) != 0 )
          {
            std::cerr << "onika device mirror guard : mprotect(" << (void*) r.base << "," << r.size << ",PROT_READ|PROT_WRITE) failed : " << std::strerror(errno) << std::endl;
            std::abort();
          }
        }
        g_mirror_guard_count.store( 0 );
      }

      void mirror_compare(DeviceMirrorGlobals & g, const char* when);
      void mirror_test_corrupt(DeviceMirrorGlobals & g, char what, size_t n);

      // host -> device, all blocks. mutex held.
      inline void mirror_upload(DeviceMirrorGlobals & g, int from_state)
      {
        mirror_trace( g , "upload" , from_state );
        const double t0 = mirror_now();
        mirror_cu_ok( g , hipDeviceSynchronize() , "hipDeviceSynchronize" );
        const size_t bytes_before = g.bytes_upload;
        hip_mirror_pool().begin_upload( g.n_upload );
        mirror_stage_begin_upload( g.n_upload );
        hip_mirror_pool().for_each_device_side( [&g](size_t capacity, bool live, uint8_t* & dev)
          {
            if( live && dev == nullptr )
            {
              void* p = nullptr;
              const double ta = mirror_now();
              mirror_cu_ok( g , hipMalloc( &p , capacity ) , "hipMalloc" );
              dev = reinterpret_cast<uint8_t*>( p );
              g.t_dev_alloc += mirror_now() - ta;
              g.bytes_dev_alloc += capacity;
              ++ g.n_dev_alloc;
            }
            else if( ! live && dev != nullptr )
            {
              // no live block left : nothing on the device points into this arena anymore
              mirror_cu_ok( g , hipFree( dev ) , "hipFree" );
              dev = nullptr;
              g.bytes_dev_free += capacity;
              ++ g.n_dev_free;
            }
          } );
        hip_mirror_pool().for_each_live_run( [&g](uint8_t* host, size_t bytes, uint8_t* dev)
          {
            mirror_cu_ok( g , mirror_copy( dev , host , bytes , true , true ) , "hipMemcpy (host to device)" );
            g.bytes_upload += bytes;
          } );
        g.bytes_last_upload = g.bytes_upload - bytes_before;
        g.bytes_live_last_upload = hip_mirror_pool().live_bytes();
        mirror_cu_ok( g , hipDeviceSynchronize() , "hipDeviceSynchronize" );
        ++ g.generation;
        ++ g.n_upload;
        g.t_upload += mirror_now() - t0;
        if( g.n_upload == 1 ) { g.t_first_upload = g.t_upload; g.bytes_first_upload = g.bytes_upload; g.bytes_live_first_upload = g.bytes_live_last_upload; }
        mirror_test_corrupt( g , 'u' , g.n_upload );
        if( g.check ) { mirror_compare( g , "upload" ); ++ g.n_check_upload; }
      }

      // device -> host, all blocks. mutex held.
      inline void mirror_download(DeviceMirrorGlobals & g, int from_state)
      {
        mirror_guard_unprotect( g );
        mirror_trace( g , "download" , from_state );
        const double t0 = mirror_now();
        if( ! mirror_cu_ok( g , hipDeviceSynchronize() , "hipDeviceSynchronize" ) ) return;
        hip_mirror_pool().for_each_live_run( [&g](uint8_t* host, size_t used, uint8_t* dev)
          {
            // a part without device counterpart was allocated after the last upload : nothing to bring back
            mirror_cu_ok( g , mirror_copy( host , dev , used , false , true ) , "hipMemcpy (device to host)" );
            g.bytes_download += used;
          } );
        mirror_cu_ok( g , hipDeviceSynchronize() , "hipDeviceSynchronize" );
        ++ g.n_download;
        g.t_download += mirror_now() - t0;
        mirror_test_corrupt( g , 'd' , g.n_download );
        if( g.check ) { mirror_compare( g , "download" ); ++ g.n_check_download; }
      }

      // test hook : flips one byte in the middle of the first live run, on the device side after upload n ('u') or on the
      // host side after download n ('d'). mutex held.
      void mirror_test_corrupt(DeviceMirrorGlobals & g, char what, size_t n)
      {
        if( g.corrupt_what != what || g.corrupt_at != n ) return;
        bool done = false;
        hip_mirror_pool().for_each_live_run( [&](uint8_t* host, size_t used, uint8_t* dev)
          {
            if( done || used == 0 ) return;
            done = true;
            const size_t off = used / 2;
            if( what == 'u' )
            {
              uint8_t b = 0;
              mirror_cu_ok( g , hipMemcpy( &b , dev + off , 1 , hipMemcpyDeviceToHost ) , "hipMemcpy (test)" );
              b ^= 0x01;
              mirror_cu_ok( g , hipMemcpy( dev + off , &b , 1 , hipMemcpyHostToDevice ) , "hipMemcpy (test)" );
            }
            else host[off] ^= 0x01;
            std::cerr << "onika device mirror TEST : one bit flipped on the " << ( what == 'u' ? "device" : "host" ) << " side after " << ( what == 'u' ? "upload " : "download " ) << n
                      << " , host " << (void*)( host + off ) << " , offset " << off << " of the first live run" << std::endl;
          } );
      }

      // aborts if the two sides differ. mutex held, both sides valid (state SYNCED, or a copy was just made).
      void mirror_compare(DeviceMirrorGlobals & g, const char* when)
      {
        const double t_check0 = mirror_now();
        mirror_cu_ok( g , hipDeviceSynchronize() , "hipDeviceSynchronize" );
        size_t range_index = 0;
        hip_mirror_pool().for_each_live_run( [&](uint8_t* host, size_t used, uint8_t* dev)
          {
            if( used > 0 )
            {
              if( g.scratch.size() < used ) g.scratch.resize( used );
              g.bytes_check += used;
              mirror_cu_ok( g , mirror_copy( g.scratch.data() , dev , used , false , false ) , "hipMemcpy (check)" );
              if( std::memcmp( g.scratch.data() , host , used ) != 0 )
              {
                size_t first = 0; while( g.scratch[first] == host[first] ) ++ first;
                size_t n_diff = 0; for(size_t i=0;i<used;i++) if( g.scratch[i] != host[i] ) ++ n_diff;
                std::cerr << "onika device mirror check FAILED (" << when << ") : block #" << range_index << " host " << (void*) host << " device " << (void*) dev
                          << " : " << n_diff << " of " << used << " bytes differ, first at offset " << first << " (page " << first/4096 << ")" << std::endl;
                void* frames[48];
                const int n = backtrace( frames , 48 );
                backtrace_symbols_fd( frames , n , 2 );
                std::abort();
              }
            }
            ++ range_index;
          } );
        ++ g.n_check;
        g.t_check += mirror_now() - t_check0;
      }

      // fills the side that just became stale with a pattern that reads as NaN. mutex held.
      inline void mirror_poison(DeviceMirrorGlobals & g, bool device_side)
      {
        hip_mirror_pool().for_each_range( [&](uint8_t* host, size_t used, size_t, uint8_t* & dev)
          {
            if( dev == nullptr || used == 0 ) return;
            if( device_side ) mirror_cu_ok( g , hipMemset( dev , 0xFF , used ) , "hipMemset" );
            else std::memset( host , 0xFF , used );
          } );
      }

      void device_mirror_at_exit()
      {
        auto & g = device_mirror_globals();
        std::lock_guard<std::mutex> lock( g.mutex );
        g.exiting = true;
        const int s = DeviceMirror::s_state.load();
        if( s == DeviceMirror::DEVICE_NEWER ) mirror_download( g , s );
        else if( s == DeviceMirror::SYNCED && g.check ) { mirror_compare( g , "exit" ); ++ g.n_check_synced; }
        DeviceMirror::s_state.store( DeviceMirror::HOST_NEWER );
        if( g.stats )
        {
          char line[448];
          std::snprintf( line , sizeof(line) , "onika device mirror [pid %d] : %zu uploads %.1f MB %.1f ms , %zu downloads %.1f MB %.1f ms , %zu checks\n"
                       , int(getpid()) , g.n_upload , g.bytes_upload/1048576.0 , g.t_upload*1e3 , g.n_download , g.bytes_download/1048576.0 , g.t_download*1e3 , g.n_check );
          std::cerr << line << std::flush;
          size_t n_ranges = 0 , host_capacity = 0 , host_used = 0;
          hip_mirror_pool().for_each_range( [&](uint8_t*, size_t used, size_t capacity, uint8_t* &) { ++ n_ranges; host_capacity += capacity; host_used += used; } );
          std::snprintf( line , sizeof(line) , "onika device mirror memory [pid %d] : %zu host ranges %.1f MB , %.1f MB in use , %zu device allocations %.1f MB %.1f ms , first upload %.1f MB %.1f ms\n"
                       , int(getpid()) , n_ranges , host_capacity/1048576.0 , host_used/1048576.0 , g.n_dev_alloc , g.bytes_dev_alloc/1048576.0 , g.t_dev_alloc*1e3 , g.bytes_first_upload/1048576.0 , g.t_first_upload*1e3 );
          std::cerr << line << std::flush;
          std::snprintf( line , sizeof(line) , "onika device mirror live [pid %d] : first upload %.1f MB copied , %.1f MB live ; last upload %.1f MB copied , %.1f MB live ; %zu device releases %.1f MB , %.1f MB device memory held\n"
                       , int(getpid()) , g.bytes_first_upload/1048576.0 , g.bytes_live_first_upload/1048576.0 , g.bytes_last_upload/1048576.0 , g.bytes_live_last_upload/1048576.0
                       , g.n_dev_free , g.bytes_dev_free/1048576.0 , ( g.bytes_dev_alloc - g.bytes_dev_free )/1048576.0 );
          std::cerr << line << std::flush;
          {
            char what[256];
            hip_mirror_pool().arena_stats( what , sizeof(what) );
            std::snprintf( line , sizeof(line) , "onika device mirror arenas [pid %d] : %s\n" , int(getpid()) , what );
            std::cerr << line << std::flush;
          }
          {
            auto & st = mirror_stage();
            char how[256];
            const char* why = st.stage_uploads_set ? "ONIKA_HIP_DEVICE_MIRROR_STAGE_UPLOADS" : ( st.xnack ? "HSA_XNACK=1" : "HSA_XNACK off" );
            if( st.buf == nullptr ) std::snprintf( how , sizeof(how) , "all direct (ONIKA_HIP_DEVICE_MIRROR_STAGE_MB=0)" );
            else if( st.direct_from_start ) std::snprintf( how , sizeof(how) , "arenas direct (%s, %zu direct) , the others through a %zu MB page-locked buffer" , why , st.n_arena_direct , st.size >> 20 );
            else if( st.stage_uploads == 0 ) std::snprintf( how , sizeof(how) , "all through a %zu MB page-locked buffer (%s)" , st.size >> 20 , why );
            else std::snprintf( how , sizeof(how) , "arenas through a %zu MB page-locked buffer for %zu uploads then direct (%s, %zu direct) , the others through the buffer" , st.size >> 20 , st.stage_uploads , why , st.n_arena_direct );
            std::snprintf( line , sizeof(line) , "onika device mirror copies [pid %d] : %s , %zu host to device , %zu device to host , %zu device buffer uploads %.1f MB %.1f ms\n"
                         , int(getpid()) , how , st.n_to_device , st.n_to_host , st.n_buffers , st.bytes_buffers/1048576.0 , st.t_buffers*1e3 );
            std::cerr << line << std::flush;
          }
          if( g.check )
          {
            std::snprintf( line , sizeof(line) , "onika device mirror checks [pid %d] : %zu compares of the two sides , %.1f MB %.1f ms : %zu after an upload , %zu after a download , %zu when both sides stop being valid ; %zu resyncs (every %zu device write acquisitions)\n"
                         , int(getpid()) , g.n_check , g.bytes_check/1048576.0 , g.t_check*1e3 , g.n_check_upload , g.n_check_download , g.n_check_synced , g.n_resync , g.resync );
            std::cerr << line << std::flush;
          }
          if( g.n_guard > 0 || g.check )
          {
            std::snprintf( line , sizeof(line) , "onika device mirror guard [pid %d] : %s , host side made inaccessible %zu times , up to %zu pages\n" , int(getpid()) , g.guard ? "on" : "off" , g.n_guard , g.guard_pages );
            std::cerr << line << std::flush;
          }
        }
      }
    }

    // see onika_hip_prefetch_to_device. Large blocks have their own range, they may be prefetched.
    bool hip_managed_range_is_shared(const void* ptr)
    {
      return hip_managed_placement() == HipManagedPlacement::POOL
          && ( hip_managed_pool().in_arena(ptr) || hip_mirror_pool().in_arena(ptr) );
    }
#   endif

    // ---------------- device mirror ----------------

#   if defined(ONIKA_CUDA_VERSION) && ! defined(ONIKA_HIP_VERSION)
    /*
      Placement of managed (cudaMallocManaged) memory on CUDA devices, chosen by GenericHostAllocator::set_gpu_memory_mode
      (STANDARD : migration, POOL : device or pool). ONIKA_CUDA_MANAGED_PLACEMENT has priority over it, one of :

      device : managed blocks are carved out of a few large managed arenas whose preferred location is the GPU, and
        recycled through per size free lists. POOL means device on GPUs whose memory is directly accessed by the host
        (GH200 : cudaDevAttrDirectManagedMemAccessFromHost) : nothing migrates, the host reads and writes GPU memory
        in place. One cudaMallocManaged per grid cell costs about 50 us each time a cell is resized, and its pages have
        to migrate again.
      pool : same arenas, without preferred location (pages migrate on demand). What POOL means on all other GPUs.
      migration (default) : one cudaMallocManaged per block.

      ONIKA_CUDA_MANAGED_ARENA_MB (default 256) and ONIKA_CUDA_MANAGED_POOL_MAX_KB (default 4096, largest pooled block)
      tune the pool. Larger blocks get their own cudaMallocManaged, with the same preferred location.

      The pool starts when init_cuda selects the GPU of the process (set_managed_memory_device) : the current device is
      a per thread setting of CUDA, and blocks are also allocated by OpenMP threads, which never set it. Blocks
      allocated before are plain cudaMallocManaged blocks. A block is released according to its address.
    */
    namespace
    {
      struct CudaManagedPool
      {
        static inline constexpr size_t PAGE = 4096;
        static inline constexpr size_t UNIT = 256;                   // block size and alignment granularity
        static inline constexpr size_t MAX_ALIGN = 4096;

        struct Arena { uint8_t* base = nullptr; size_t capacity = 0; size_t used = 0; size_t n_live = 0; };

        std::mutex m_mutex;
        std::vector<Arena> m_arenas;                                 // sorted by base address
        uint8_t* m_current = nullptr;                                // base of the arena new blocks are carved from
        std::unordered_map< size_t , std::vector<uint8_t*> > m_free; // released blocks, by block size
        size_t m_arena_size = 0;
        size_t m_pool_max = 0;
        int m_device = -1;                                           // preferred location, none if negative
        std::atomic<bool> m_enabled { false };

        static inline size_t env_size(const char* name, size_t dflt)
        {
          const char* e = std::getenv(name);
          if( e == nullptr || e[0] == '\0' ) return dflt;
          char* endp = nullptr;
          const unsigned long long v = std::strtoull( e , &endp , 10 );
          return ( endp == e || v == 0 ) ? dflt : static_cast<size_t>(v);
        }

        inline void start(int device)
        {
          int direct_access = 0;
          ONIKA_CU_CHECK_ERRORS( cudaDeviceGetAttribute( & direct_access , cudaDevAttrDirectManagedMemAccessFromHost , device ) );
          const char* e = std::getenv("ONIKA_CUDA_MANAGED_PLACEMENT");
          const std::string placement = ( e != nullptr && e[0] != '\0' ) ? e
                                      : ( GenericHostAllocator::s_gpu_memory_mode != GpuMemoryMode::POOL ? "migration" : ( direct_access ? "device" : "pool" ) );
          if( placement != "device" && placement != "pool" && placement != "migration" )
          {
            std::cerr << "ONIKA_CUDA_MANAGED_PLACEMENT=" << placement << " is not one of device, pool, migration" << std::endl;
            std::abort();
          }
          std::lock_guard<std::mutex> lock(m_mutex);
          m_arena_size = ( std::max( env_size("ONIKA_CUDA_MANAGED_ARENA_MB",256) , size_t(1) ) << 20 );
          m_pool_max = std::min( env_size("ONIKA_CUDA_MANAGED_POOL_MAX_KB",4096) << 10 , m_arena_size / 4 );
          m_device = ( placement == "device" ) ? device : -1;
          m_enabled.store( placement != "migration" );
        }

        // block size served for a request of n bytes : whole units, 8 sizes per power of two above 8 units
        static inline size_t block_size(size_t n)
        {
          size_t step = UNIT;
          if( n > 8 * UNIT )
          {
            const int b = 63 - __builtin_clzll( static_cast<unsigned long long>( n - 1 ) ); // 2^b < n <= 2^(b+1)
            step = size_t(1) << ( b - 3 );
          }
          return ( ( std::max( n , size_t(1) ) + step - 1 ) / step ) * step;
        }

        static inline bool is_aligned(const uint8_t* p, size_t a) { return ( reinterpret_cast<uintptr_t>(p) % a ) == 0; }

        // arena that holds p, m_arenas.end() if none. mutex held.
        inline std::vector<Arena>::iterator find_arena(const uint8_t* p)
        {
          auto it = std::upper_bound( m_arenas.begin() , m_arenas.end() , p , [](const uint8_t* x, const Arena& ar)->bool { return x < ar.base; } );
          if( it == m_arenas.begin() ) return m_arenas.end();
          -- it;
          return ( p < it->base + it->capacity ) ? it : m_arenas.end();
        }

        inline uint8_t* malloc_managed(size_t n) const
        {
          void* ptr = nullptr;
          ONIKA_CU_CHECK_ERRORS( ONIKA_CU_MALLOC_MANAGED( &ptr, n ) );
          if( ptr != nullptr && m_device >= 0 )
          {
#           if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
            cudaMemLocation loc {}; loc.type = cudaMemLocationTypeDevice; loc.id = m_device;
            ONIKA_CU_CHECK_ERRORS( cudaMemAdvise( ptr , n , cudaMemAdviseSetPreferredLocation , loc ) );
#           else
            ONIKA_CU_CHECK_ERRORS( cudaMemAdvise( ptr , n , cudaMemAdviseSetPreferredLocation , m_device ) );
#           endif
          }
          return reinterpret_cast<uint8_t*>(ptr);
        }

        // n : requested bytes, trailer included
        inline void* allocate(size_t n, size_t a)
        {
          a = std::max( a , size_t(1) );
          const size_t bsize = block_size(n);
          if( ! m_enabled.load() || a > MAX_ALIGN || bsize > m_pool_max ) return malloc_managed(n);

          std::lock_guard<std::mutex> lock(m_mutex);
          auto & fl = m_free[bsize];
          // blocks are aligned on a unit at least, a block released by a request with a smaller alignment may not fit
          for(size_t i=fl.size() , tries=0 ; i>0 && tries<8 ; i-- , tries++)
          {
            uint8_t* ptr = fl[i-1];
            if( ! is_aligned(ptr,a) ) continue;
            fl[i-1] = fl.back();
            fl.pop_back();
            ++ find_arena(ptr)->n_live;
            return ptr;
          }

          if( m_current != nullptr )
          {
            Arena & ar = * find_arena(m_current);
            const size_t al = std::max( a , UNIT );
            const size_t off = ( ( ar.used + al - 1 ) / al ) * al;
            if( off + bsize <= ar.capacity )
            {
              ar.used = off + bsize;
              ++ ar.n_live;
              return ar.base + off;
            }
          }

          uint8_t* base = malloc_managed( m_arena_size );
          if( base == nullptr ) return nullptr;
          if( ! is_aligned(base,PAGE) )
          {
            std::cerr << "cudaMallocManaged returned an arena that is not aligned on a page boundary" << std::endl;
            std::abort();
          }
          const Arena ar { base , m_arena_size , bsize , 1 };
          m_arenas.insert( std::upper_bound( m_arenas.begin() , m_arenas.end() , ar , [](const Arena& x, const Arena& y)->bool { return x.base < y.base; } ) , ar );
          m_current = base;
          return base;
        }

        // n : requested bytes, trailer included
        inline void deallocate(void* vptr, size_t n)
        {
          uint8_t* to_free = reinterpret_cast<uint8_t*>(vptr);
          {
            std::lock_guard<std::mutex> lock(m_mutex);
            auto it = find_arena(to_free);
            if( it != m_arenas.end() )
            {
              m_free[ block_size(n) ].push_back( to_free );
              if( -- it->n_live > 0 || it->base == m_current ) return;
              // no live block left : gives the memory back (rank 0 reads the whole system before it is distributed)
              const uint8_t* b = it->base; const uint8_t* e = it->base + it->capacity;
              for(auto & fl : m_free)
              {
                auto & v = fl.second;
                v.erase( std::remove_if( v.begin() , v.end() , [b,e](const uint8_t* p)->bool { return p >= b && p < e; } ) , v.end() );
              }
              to_free = it->base;
              m_arenas.erase( it );
            }
          }
          ONIKA_CU_CHECK_ERRORS( ONIKA_CU_FREE(to_free) );
        }
      };

      inline CudaManagedPool & cuda_managed_pool()
      {
        // never destroyed : blocks may be released by static destructors, after the device has been finalized
        static CudaManagedPool * s_pool = new CudaManagedPool();
        return *s_pool;
      }
    }

    void GenericHostAllocator::set_managed_memory_device(int device) { cuda_managed_pool().start( device ); }
#   else
    void GenericHostAllocator::set_managed_memory_device(int) {}
#   endif

    std::atomic<int> DeviceMirror::s_state { DeviceMirror::HOST_NEWER };

#   ifdef ONIKA_HIP_VERSION

    bool DeviceMirror::enabled()
    {
      return device_mirror_globals().enabled && GenericHostAllocator::cuda_enabled();
    }

    bool DeviceMirror::check_enabled()
    {
      return device_mirror_globals().check;
    }

    void DeviceMirror::host_write_slow()
    {
      auto & g = device_mirror_globals();
      std::lock_guard<std::mutex> lock( g.mutex );
      const int s = s_state.load();
      if( s == HOST_NEWER ) return;
      if( s == DEVICE_NEWER ) mirror_download( g , s );
      else if( g.check ) { mirror_compare( g , "host write" ); ++ g.n_check_synced; }
      if( g.check ) mirror_poison( g , true );
      s_state.store( HOST_NEWER , std::memory_order_release );
    }

    void DeviceMirror::host_read_slow()
    {
      auto & g = device_mirror_globals();
      std::lock_guard<std::mutex> lock( g.mutex );
      const int s = s_state.load();
      if( s != DEVICE_NEWER ) return;
      mirror_download( g , s );
      s_state.store( SYNCED , std::memory_order_release );
    }

    void DeviceMirror::host_read_slow(const void* ptr)
    {
      bool inside = false;
      const uint8_t* a = reinterpret_cast<const uint8_t*>( ptr );
      hip_mirror_pool().for_each_range( [&](uint8_t* host, size_t, size_t capacity, uint8_t* &) { if( a >= host && a < host + capacity ) inside = true; } );
      if( inside ) host_read_slow();
    }

    bool DeviceMirror::device_acquire(bool write)
    {
      const int s0 = s_state.load(std::memory_order_acquire);
      auto & g = device_mirror_globals();
      if( s0 == DEVICE_NEWER && write && g.resync > 0 && ( g.n_acquire_write.fetch_add(1) + 1 ) % g.resync == 0 )
      {
        // check mode : the device content goes to the host and back, through a poisoned device side. Whatever the
        // copies do not carry is lost, and the two sides are compared after each copy.
        std::lock_guard<std::mutex> lock( g.mutex );
        if( ! g.exiting && s_state.load() == DEVICE_NEWER )
        {
          mirror_download( g , DEVICE_NEWER );
          mirror_poison( g , true );
          mirror_upload( g , DEVICE_NEWER );
          mirror_poison( g , false );
          mirror_guard_protect( g );
          ++ g.n_resync;
        }
        return true;
      }
      if( s0 == DEVICE_NEWER || ( s0 == SYNCED && ! write ) ) return true;
      if( ! ( g.enabled && GenericHostAllocator::cuda_enabled() ) ) return false;
      std::lock_guard<std::mutex> lock( g.mutex );
      if( g.exiting ) return false;
      const int s = s_state.load();
      if( s == HOST_NEWER ) mirror_upload( g , s );
      else if( s == SYNCED && write && g.check ) { mirror_compare( g , "device write" ); ++ g.n_check_synced; }
      if( write && s != DEVICE_NEWER )
      {
        if( g.check ) mirror_poison( g , false );
        mirror_guard_protect( g );
        s_state.store( DEVICE_NEWER , std::memory_order_release );
      }
      else if( s == HOST_NEWER )
      {
        s_state.store( SYNCED , std::memory_order_release );
      }
      return true;
    }

    uint64_t DeviceMirror::generation()
    {
      auto & g = device_mirror_globals();
      std::lock_guard<std::mutex> lock( g.mutex );
      return g.generation;
    }

    std::vector<DeviceMirror::Range> DeviceMirror::ranges()
    {
      std::vector<Range> r;
      hip_mirror_pool().for_each_range( [&r](uint8_t* host, size_t, size_t capacity, uint8_t* & dev)
        {
          if( dev != nullptr ) r.push_back( Range{ host , capacity , dev - host } );
        } );
      std::sort( r.begin() , r.end() , [](const Range& a, const Range& b)->bool { return a.host < b.host; } );
      return r;
    }

    void* DeviceBuffer::reserve(size_t n)
    {
      if( n > m_capacity || m_device_ptr == nullptr )
      {
        release();
        const size_t cap = std::max( n + n / 8 , size_t(4096) );
        ONIKA_CU_CHECK_ERRORS( hipMalloc( &m_device_ptr , cap ) );
        m_capacity = cap;
      }
      invalidate();
      return m_device_ptr;
    }

    void DeviceBuffer::upload(const void* host, size_t n, size_t off)
    {
      if( n == 0 ) return;
      if( off + n > m_capacity ) { std::cerr << "DeviceBuffer::upload : out of bounds" << std::endl; std::abort(); }
      const double t0 = mirror_now();
      ONIKA_CU_CHECK_ERRORS( mirror_copy( reinterpret_cast<uint8_t*>(m_device_ptr) + off , host , n , true , false ) );
      auto & st = mirror_stage();
      std::lock_guard<std::mutex> lock( st.mutex );
      ++ st.n_buffers;
      st.bytes_buffers += n;
      st.t_buffers += mirror_now() - t0;
    }

    bool DeviceBuffer::matches(const void* host, size_t n, size_t off) const
    {
      if( n == 0 ) return true;
      if( m_device_ptr == nullptr || off + n > m_capacity ) return false;
      std::vector<uint8_t> tmp( n );
      ONIKA_CU_CHECK_ERRORS( hipDeviceSynchronize() );
      ONIKA_CU_CHECK_ERRORS( mirror_copy( tmp.data() , reinterpret_cast<const uint8_t*>(m_device_ptr) + off , n , false , false ) );
      return std::memcmp( tmp.data() , host , n ) == 0;
    }

    void DeviceBuffer::release()
    {
      if( m_device_ptr != nullptr ) { (void) hipFree( m_device_ptr ); }
      m_device_ptr = nullptr;
      m_capacity = 0;
      invalidate();
    }

#   else

    bool DeviceMirror::enabled() { return false; }
    bool DeviceMirror::check_enabled() { return false; }
    bool DeviceBuffer::matches(const void*, size_t, size_t) const { return false; }
    void DeviceMirror::host_write_slow() { s_state.store( HOST_NEWER ); }
    void DeviceMirror::host_read_slow() {}
    void DeviceMirror::host_read_slow(const void*) {}
    bool DeviceMirror::device_acquire(bool) { return false; }
    uint64_t DeviceMirror::generation() { return 0; }
    std::vector<DeviceMirror::Range> DeviceMirror::ranges() { return {}; }
    void* DeviceBuffer::reserve(size_t) { std::cerr << "DeviceBuffer is only available with HIP devices" << std::endl; std::abort(); return nullptr; }
    void DeviceBuffer::upload(const void*, size_t, size_t) {}
    void DeviceBuffer::release() { m_device_ptr = nullptr; m_capacity = 0; invalidate(); }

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

    GpuMemoryMode GenericHostAllocator::s_gpu_memory_mode = GpuMemoryMode::STANDARD;

    void GenericHostAllocator::set_gpu_memory_mode(GpuMemoryMode m)
    {
#     ifdef ONIKA_HIP_VERSION
      if( m != s_gpu_memory_mode && s_hip_placement_used.load() )
      {
        std::cerr << "GPU memory mode cannot change after the first GPU-addressable allocation of the process" << std::endl;
        std::abort();
      }
#     endif
      s_gpu_memory_mode = m;
      s_unified_memory = ( m == GpuMemoryMode::UNIFIED );
    }

    std::string GenericHostAllocator::gpu_memory_env_override()
    {
#     if defined(ONIKA_HIP_VERSION)
      const auto names = { "ONIKA_HIP_MANAGED_PLACEMENT" , "ONIKA_HIP_MANAGED_MIGRATION" , "ONIKA_HIP_DEVICE_MIRROR" };
#     elif defined(ONIKA_CUDA_VERSION)
      const auto names = { "ONIKA_CUDA_MANAGED_PLACEMENT" };
#     else
      const std::initializer_list<const char*> names = {};
#     endif
      std::string s;
      if( s_gpu_memory_mode == GpuMemoryMode::UNIFIED ) return s;   // no managed allocation : nothing to override
      for(const char* n : names)
      {
        const char* e = std::getenv(n);
        if( e != nullptr && e[0] != '\0' ) s += ( s.empty() ? "" : " " ) + std::string(n) + "=" + e;
      }
      return s;
    }

    std::string GenericHostAllocator::gpu_memory_mode_name()
    {
      if( s_gpu_memory_mode == GpuMemoryMode::UNIFIED ) return "unified";
#     if defined(ONIKA_HIP_VERSION)
      switch( hip_managed_placement() )
      {
        case HipManagedPlacement::POOL : return device_mirror_globals().enabled ? "mirror" : "pool";
        case HipManagedPlacement::HOST : return "host";
        default : return "standard";
      }
#     elif defined(ONIKA_CUDA_VERSION)
      const char* e = std::getenv("ONIKA_CUDA_MANAGED_PLACEMENT");
      if( e != nullptr && e[0] != '\0' ) return ( std::string(e) == "migration" ) ? "standard" : "pool";
#     endif
      return ( s_gpu_memory_mode == GpuMemoryMode::STANDARD ) ? "standard" : "pool";
    }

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
      return get_policy() != HostAllocationPolicy::MALLOC;
    }
    
    void GenericHostAllocator::set_gpu_addressable_allocation(bool yn )
    {
      m_alloc_policy = ( yn ? HostAllocationPolicy::CUDA_HOST : HostAllocationPolicy::MALLOC );
    }

    void GenericHostAllocator::set_device_mirrored(bool yn)
    {
      // unified memory (APU) needs no device copy : the mirror stays off
      if( yn && m_alloc_policy == HostAllocationPolicy::CUDA_HOST && DeviceMirror::enabled() && ! s_unified_memory )
      {
        m_alloc_policy = HostAllocationPolicy::CUDA_HOST_MIRROR;
      }
      else if( ! yn && m_alloc_policy == HostAllocationPolicy::CUDA_HOST_MIRROR )
      {
        m_alloc_policy = HostAllocationPolicy::CUDA_HOST;
      }
    }

    bool GenericHostAllocator::device_mirrored() const
    {
      return get_policy() == HostAllocationPolicy::CUDA_HOST_MIRROR;
    }


    MemoryChunkInfo GenericHostAllocator::memory_info( void* ptr , size_t s ) const
    {
      // the trailer is read from host memory : if this block is device mirrored, its host side must be valid
      DeviceMirror::host_read( ptr );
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
      bool flags_ok = ( mem_type==HostAllocationPolicy::CUDA_HOST || mem_type==HostAllocationPolicy::CUDA_HOST_MIRROR
                     || mem_type==HostAllocationPolicy::MALLOC || mem_type==HostAllocationPolicy::UNIFIED_HOST ) && (a2==a) ;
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
      return ( mem_type == HostAllocationPolicy::CUDA_HOST || mem_type == HostAllocationPolicy::CUDA_HOST_MIRROR
            || mem_type == HostAllocationPolicy::UNIFIED_HOST );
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
          cuda_managed_pool().deallocate( info.alloc_base , s + add_info_size );
#         else
          std::cerr << "Free memory with type CUDA_HOST but cuda is not available" << std::endl;
          std::abort();
#         endif
          break;
        case HostAllocationPolicy::CUDA_HOST_MIRROR :
          if( s_enable_debug_log ) { _Pragma("omp critical(dbg_mesg)") std::cout<<"CUDA(mirror): free "<<info.size()<<" bytes @"<<info.base_ptr()<<" align="<<info.alignment()<<std::endl; }
#         if defined(ONIKA_HIP_VERSION)
          hip_mirror_pool().deallocate( info.alloc_base , s + add_info_size );
#         else
          std::cerr << "Free memory with type CUDA_HOST_MIRROR but HIP is not available" << std::endl;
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
          ptr = cuda_managed_pool().allocate( s + add_info_size , a );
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

        case HostAllocationPolicy::CUDA_HOST_MIRROR :
        {
#         if defined(ONIKA_HIP_VERSION)
          ptr = hip_mirror_pool().allocate( s + add_info_size , a );
          auto pa = reinterpret_cast<uint8_t*>(ptr) - (uint8_t*)nullptr;
          if( ( pa % a ) != 0 )
          {
            std::cerr << "mirrored pool returned a pointer that is not aligned on a "<<a<<" bytes boundary"<<std::endl;
            std::abort();
          }
          if( s_enable_debug_log ) { _Pragma("omp critical(dbg_mesg)") std::cout<<"CUDA(mirror): alloc "<<s + add_info_size<<" ("<<s<<"+"<<add_info_size<<") bytes @"<<ptr<< " , align="<<a<<std::endl; }
#         else
          std::cerr << "HIP is disabled, no support for CUDA_HOST_MIRROR allocation policy"<<std::endl;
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

