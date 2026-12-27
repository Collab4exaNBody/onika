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

#pragma once

#include <string>
#include <onika/memory/simd.h>
#include <onika/cuda/cuda.h>
#include <yaml-cpp/yaml.h>
#include <cstdlib>
#include <vector>
#include <algorithm>

namespace onika
{
  namespace memory
  {
    /*
      Host allocation kinds
    */
    enum class HostAllocationPolicy
    {
      MALLOC = 0,
      CUDA_HOST = 1,
      UNIFIED_HOST = 2,
      CUDA_HOST_MIRROR = 3
    };

    /*
      Where the memory shared by the CPU and the GPU lives (configuration.onika.gpu_memory) :
      STANDARD : one managed allocation per block, pages move between CPU and GPU on demand
      POOL     : blocks carved out of a few large managed arenas. Resident in CPU memory with HIP, in GPU memory on GH200
      MIRROR   : POOL, plus a device memory copy of the particle arrays (HIP only, see onika/memory/device_mirror.h)
      UNIFIED  : ordinary CPU memory, for GPUs that share it (APU)
    */
    enum class GpuMemoryMode { STANDARD , POOL , MIRROR , UNIFIED };

#ifdef ONIKA_CUDA_VERSION
    static inline constexpr HostAllocationPolicy CUDA_FALLBACK_ALLOC_POLICY = HostAllocationPolicy::CUDA_HOST;
#else
    static inline constexpr HostAllocationPolicy CUDA_FALLBACK_ALLOC_POLICY = HostAllocationPolicy::MALLOC;
#endif

    // prefered default alignment and chunk size on this machine
#ifndef ONIKA_DEFAULT_ALIGNMENT
    static inline constexpr size_t DEFAULT_ALIGNMENT = SimdRequirements<double>::alignment;
#else
    static inline constexpr size_t DEFAULT_ALIGNMENT = ONIKA_DEFAULT_ALIGNMENT;
#endif

#ifndef ONIKA_DEFAULT_CHUNK_SIZE
    static inline constexpr size_t DEFAULT_CHUNK_SIZE = SimdRequirements<float>::chunksize;
#else
    static inline constexpr size_t DEFAULT_CHUNK_SIZE = ONIKA_DEFAULT_CHUNK_SIZE;
#endif

#ifndef ONIKA_MINIMUM_CUDA_ALIGNMENT
    static inline constexpr size_t MINIMUM_CUDA_ALIGNMENT = 256;
#else
    static inline constexpr size_t MINIMUM_CUDA_ALIGNMENT = ONIKA_MINIMUM_CUDA_ALIGNMENT;
#endif

    struct MemoryChunkInfo
    {
      void *alloc_base = nullptr;
      size_t alloc_size = 0;
      uint32_t alloc_flags = 0;

      inline HostAllocationPolicy mem_type() const { return static_cast<HostAllocationPolicy>(alloc_flags & 0xFF); }
      inline unsigned int alignment() const { return alloc_flags >> 8; }
      inline void *base_ptr() const { return alloc_base; }
      inline size_t size() const { return alloc_size; }
    };

    /*
      Configurable host allocator, based on malloc, cudaMallocManaged, or malloc for unified-memory GPUs
    */
    struct GenericHostAllocator
    {
      static inline constexpr size_t DefaultAlignBytes = std::max(MINIMUM_CUDA_ALIGNMENT, DEFAULT_ALIGNMENT);
      static inline constexpr size_t add_info_size = sizeof(size_t) + sizeof(uint32_t);

      static bool s_enable_debug_log;
      static void set_debug_log(bool b);

      MemoryChunkInfo memory_info(void *ptr, size_t s) const;
      void *allocate(size_t s, size_t a) const;
      void deallocate(void *ptr, size_t s) const;
      bool is_gpu_addressable(void *ptr, size_t s) const;
      bool operator==(const GenericHostAllocator &other) const;
      HostAllocationPolicy get_policy() const;
      bool allocates_gpu_addressable() const;
      void set_gpu_addressable_allocation(bool yn);
      // call after set_gpu_addressable_allocation(true) : blocks get a device memory counterpart, if available and enabled
      void set_device_mirrored(bool yn);
      bool device_mirrored() const;

      HostAllocationPolicy m_alloc_policy = HostAllocationPolicy::MALLOC;

      static bool s_unified_memory;
      static bool unified_memory();
      static void set_unified_memory(bool yn);

      // Set once, before the first GPU-addressable allocation. The environment variables ONIKA_HIP_MANAGED_PLACEMENT,
      // ONIKA_HIP_DEVICE_MIRROR and ONIKA_CUDA_MANAGED_PLACEMENT have priority over it (see src/cuda/allocator.cpp).
      static GpuMemoryMode s_gpu_memory_mode;
      static void set_gpu_memory_mode(GpuMemoryMode m);
      // mode really in use, and the environment variable that decided it, if any (empty otherwise)
      static std::string gpu_memory_mode_name();
      static std::string gpu_memory_env_override();

      // GPU of this process, set once by init_cuda : starts the pool of managed memory blocks of CUDA devices, if it is
      // enabled (GpuMemoryMode::POOL or ONIKA_CUDA_MANAGED_PLACEMENT). No effect with HIP or without GPU.
      static void set_managed_memory_device(int device);

#ifdef ONIKA_CUDA_VERSION
      static bool s_enable_cuda;
      static bool cuda_enabled();
      static void set_cuda_enabled(bool yn);
#else
      static inline constexpr bool cuda_enabled() { return false; }
      static inline constexpr void set_cuda_enabled(bool) {}
#endif
    };

    /*
      While such an object exists, managed blocks allocated by the same thread get their own managed range instead of a part
      of an arena of the HIP pool, so that they can be prefetched to the GPU (see onika_hip_prefetch_to_device). For work
      arrays of the GPU that rarely grow: such an allocation is slow. No effect without the HIP pool.
    */
    struct ManagedOwnRangeScope
    {
      ManagedOwnRangeScope();
      ~ManagedOwnRangeScope();
      ManagedOwnRangeScope(const ManagedOwnRangeScope&) = delete;
      ManagedOwnRangeScope& operator = (const ManagedOwnRangeScope&) = delete;
      static bool active();
    private:
      bool m_previous = false;
    };

    // STL compatible host memory allocator.
    template <class T>
    struct CudaManagedAllocator
    {
      typedef T value_type;

      inline T *allocate(std::size_t n)
      {
        constexpr size_t al = (CUDA_FALLBACK_ALLOC_POLICY == HostAllocationPolicy::CUDA_HOST) ? std::max(alignof(T), MINIMUM_CUDA_ALIGNMENT) : alignof(T);
        return static_cast<T *>(GenericHostAllocator{CUDA_FALLBACK_ALLOC_POLICY}.allocate(sizeof(T) * n, al));
      }

      inline void deallocate(T *p, std::size_t n)
      {
        GenericHostAllocator{CUDA_FALLBACK_ALLOC_POLICY}.deallocate(p, sizeof(T) * n);
      }

      template <class U>
      inline bool operator==(const U &) const { return false; }
      inline bool operator==(const CudaManagedAllocator<T> &) const { return true; }

      template <class U>
      inline bool operator!=(const U &other) const { return !(*this == other); }
    };

    // default allocator used if none provided
    using DefaultAllocator = GenericHostAllocator;

    template <class T>
    struct NullAllocator
    {
      typedef T value_type;
      ONIKA_HOST_DEVICE_FUNC inline T *allocate(std::size_t n) { return nullptr; }
      ONIKA_HOST_DEVICE_FUNC inline void deallocate(T *p, std::size_t n) {}

      template <class U>
      ONIKA_HOST_DEVICE_FUNC inline bool operator==(const U &) const { return false; }
      ONIKA_HOST_DEVICE_FUNC inline bool operator==(const NullAllocator<T> &) const { return true; }

      template <class U>
      ONIKA_HOST_DEVICE_FUNC inline bool operator!=(const U &other) const { return !(*this == other); }
    };

    // Host-Device compatible STL vectors
    template <class T>
    using CudaMMVector = std::vector<T, CudaManagedAllocator<T>>;

    /*
     * Simple array with managed memory allocation.
     * WARNING: this is not a std::vector, resize fully deallocates and reallocates memory at each call,
     * and elements are NOT conserved across resize
     */
    template <class T>
    struct CudaMMArray
    {
      T *m_data_pointer = nullptr;
      size_t m_size = 0;
      ONIKA_HOST_DEVICE_FUNC inline const T &operator[](size_t i) const { return m_data_pointer[i]; }
      ONIKA_HOST_DEVICE_FUNC inline T &operator[](size_t i) { return m_data_pointer[i]; }
      ONIKA_HOST_DEVICE_FUNC inline size_t size() const { return m_size; }
      inline void resize(size_t sz)
      {
        if (m_data_pointer != nullptr)
          CudaManagedAllocator<T>::deallocate(m_data_pointer, m_size);
        m_size = sz;
        if (m_size > 0)
          m_data_pointer = CudaManagedAllocator<T>::allocate(m_size);
        else
          m_data_pointer = nullptr;
      }
      inline void clear() { resize(0); }
      inline T *begin() const { return m_data_pointer; }
      inline T *end() const { return m_data_pointer + m_size; }
      inline ~CudaMMArray() { clear(); }
    };

    // useful macro to indicate the compiler a pointer is aligned
#ifndef __CUDACC__
#define ONIKA_ASSUME_ALIGNED(x) x = (decltype(x) __restrict__)__builtin_assume_aligned(x, ::onika::memory::DEFAULT_ALIGNMENT)
#define ONIKA__bultin_assume_aligned(x, a) __builtin_assume_aligned(x, a)
#else
#define ONIKA_ASSUME_ALIGNED(x) while (false)
#define ONIKA__bultin_assume_aligned(x, a) (x)
#endif

  } // onika::memory

} // onika

namespace YAML
{

  template <class T>
  struct convert<::onika::memory::CudaMMVector<T>>
  {
    static inline Node encode(const ::onika::memory::CudaMMVector<T> &v)
    {
      Node node;
      for (const auto &x : v)
        node.push_back(x);
      return node;
    }
    static inline bool decode(const Node &node, ::onika::memory::CudaMMVector<T> &v)
    {
      if (!node.IsSequence())
      {
        return false;
      }
      const size_t sz = node.size();
      v.clear();
      v.reserve(sz);
      for (size_t i = 0; i < sz; i++)
        v.push_back(node[i].as<T>());
      return true;
    }
  };

}
