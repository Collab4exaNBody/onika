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

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <vector>
#include <utility>
#include <type_traits>

namespace onika
{
namespace memory
{

  /*
    Device mirror of the host resident managed memory handed out with HostAllocationPolicy::CUDA_HOST_MIRROR
    (HIP devices, pool placement only).

    Every arena of the mirrored pool has a device memory buffer of the same size, so that the device counterpart of
    a host address is that address plus a per arena constant. Host code always uses the host addresses. A kernel
    may be given device addresses instead (see DeviceMirror::translate and DevicePointerTable) : it then works on
    device memory, with no page fault and no access to host memory.

    The two sides are kept consistent with whole arena copies, driven by a single state :
      HOST_NEWER   : only the host side is valid (initial state, and the only state when the mirror is disabled)
      SYNCED       : both sides hold the same bytes
      DEVICE_NEWER : only the device side is valid
    host_write() must be called before host code modifies mirrored memory (or anything a device image is derived
    from), host_read() before it reads mirrored memory, device_acquire(write) before a kernel is given device
    addresses. Copies happen only when the state requires one, they are synchronous.

    ONIKA_HIP_DEVICE_MIRROR=0 disables the mirror : CUDA_HOST_MIRROR is never selected, the state never leaves
      HOST_NEWER and device_acquire() always returns false.
    ONIKA_HIP_DEVICE_MIRROR_CHECK=1 : compares the two sides, and aborts if they differ, after every upload, after every
      download (the one made at exit included) and each time the state leaves SYNCED ; each time one side becomes
      stale, fills it with a NaN pattern. A compare reads the device side back through the page-locked buffer : it
      verifies the copies and that neither side changed while both were valid. A device side error made while the
      device side is the only valid one cannot be seen this way. While the device side is the only valid
      one, the host pages of the mirrored blocks are also made inaccessible (mprotect) : host code that touches them
      without host_read() / host_write() stops on a SIGSEGV reported with the address and a backtrace.
      ONIKA_HIP_DEVICE_MIRROR_GUARD=0 keeps the checks without this page protection.
      ONIKA_HIP_DEVICE_MIRROR_CHECK_RESYNC=N : with the checks, every N-th device_acquire(true) made while the device
      side is the valid one brings it to the host and back through a poisoned device side, as a host write followed
      by a device write would. Results must not change ; this exercises the copies and the compares in runs that
      otherwise stay on the device.
    ONIKA_HIP_DEVICE_MIRROR_STATS=1 (or ONIKA_HIP_DEVICE_MIRROR_VERBOSE=1) : prints the number, volume and time of the copies at exit.
    ONIKA_HIP_DEVICE_MIRROR_TRACE=N : prints a backtrace for N copies, after skipping ONIKA_HIP_DEVICE_MIRROR_TRACE_SKIP.
    ONIKA_HIP_DEVICE_MIRROR_LIVE_ONLY=0 : copies the whole used part of every arena, instead of the parts that hold live
      blocks, and keeps the device memory of arenas without any live block.
    ONIKA_HIP_DEVICE_MIRROR_STAGE_MB=N : size of the page-locked buffer the copies go through (default 4), 0 for
      direct copies between host memory and device memory.
    ONIKA_HIP_DEVICE_MIRROR_STAGE_UPLOADS=N : the copies of the mirrored memory go through this buffer for the first N
      uploads (default 4) and are direct afterwards, 0 = always through the buffer.
    Diagnostics on the first touch of the host pages of the arenas, off by default (no gain measured) :
      ONIKA_HIP_DEVICE_MIRROR_PREFAULT=N : N threads touch every page of an arena when it is created.
      ONIKA_HIP_DEVICE_MIRROR_HUGEPAGE=1 : madvise(MADV_HUGEPAGE) on the 2 MB aligned part of every new arena.
    ONIKA_HIP_DEVICE_MIRROR_TEST_WHOLE_UPLOADS=N : test hook, the first N uploads copy whole arenas, so that the next
      one releases the device memory of the arenas without live blocks (see tests/device_mirror_release.cu).
    ONIKA_HIP_DEVICE_MIRROR_TEST_CORRUPT=uN | dN : test hook, flips one bit of the device side right after upload N, or
      of the host side right after download N : with the checks on, the run must abort on the next compare.
  */
  struct DeviceMirror
  {
    enum State : int { HOST_NEWER = 0 , SYNCED = 1 , DEVICE_NEWER = 2 };

    struct Range
    {
      const uint8_t* host = nullptr;
      size_t size = 0;
      ptrdiff_t delta = 0; // device address - host address
    };

    static std::atomic<int> s_state;

    // true if mirrored allocation is available and enabled
    static bool enabled();

    // true if ONIKA_HIP_DEVICE_MIRROR_CHECK is set : device images should then be verified each time they are reused
    static bool check_enabled();

    // host code is about to modify mirrored memory
    static inline void host_write()
    {
      if( s_state.load(std::memory_order_acquire) != HOST_NEWER ) host_write_slow();
    }

    // host code is about to read mirrored memory
    static inline void host_read()
    {
      if( s_state.load(std::memory_order_acquire) == DEVICE_NEWER ) host_read_slow();
    }

    // same as host_read(), if ptr belongs to mirrored memory
    static inline void host_read(const void* ptr)
    {
      if( s_state.load(std::memory_order_acquire) == DEVICE_NEWER ) host_read_slow(ptr);
    }

    // A kernel is about to use device addresses of mirrored memory, and to modify it if write is true.
    // Returns false if the mirror is disabled : the caller must then use host addresses.
    static bool device_acquire(bool write);

    // incremented each time host memory is copied to the device : device images derived from host data must be
    // rebuilt when it changes
    static uint64_t generation();

    // mirrored address ranges, sorted by host address. Valid until the next allocation in the mirrored pool,
    // to be called after device_acquire().
    static std::vector<Range> ranges();

    // device address of host address p if it belongs to one of the ranges, p itself otherwise
    static inline ptrdiff_t delta(const std::vector<Range>& r, const void* p)
    {
      const uint8_t* a = reinterpret_cast<const uint8_t*>(p);
      size_t lo = 0 , hi = r.size();
      while( lo < hi )
      {
        const size_t mid = ( lo + hi ) / 2;
        if( a < r[mid].host ) hi = mid;
        else if( a >= r[mid].host + r[mid].size ) lo = mid + 1;
        else return r[mid].delta;
      }
      return 0;
    }

    template<class T>
    static inline T* translate(const std::vector<Range>& r, T* p)
    {
      return reinterpret_cast<T*>( reinterpret_cast<uint8_t*>( const_cast< std::remove_const_t<T>* >(p) ) + delta(r,p) );
    }

    static void host_write_slow();
    static void host_read_slow();
    static void host_read_slow(const void* ptr);
  };

  /*
    Plain device memory buffer, with host to device copy. Used for device images of host data (tables of pointers
    translated to device addresses, read only copies of host arrays). Copying a DeviceBuffer gives an empty one :
    an image is rebuilt, never shared.
  */
  struct DeviceBuffer
  {
    DeviceBuffer() = default;
    inline DeviceBuffer(const DeviceBuffer&) {}
    inline DeviceBuffer(DeviceBuffer&& other) { swap(other); }
    inline DeviceBuffer& operator = (const DeviceBuffer&) { release(); return *this; }
    inline DeviceBuffer& operator = (DeviceBuffer&& other) { release(); swap(other); return *this; }
    inline ~DeviceBuffer() { release(); }

    inline void swap(DeviceBuffer& other)
    {
      std::swap( m_device_ptr , other.m_device_ptr );
      std::swap( m_capacity , other.m_capacity );
      std::swap( m_bytes , other.m_bytes );
      std::swap( m_generation , other.m_generation );
      std::swap( m_source , other.m_source );
      m_scratch.swap( other.m_scratch );
    }

    // true if the buffer holds an image of n bytes made from src at generation gen
    inline bool is_current(uint64_t gen, const void* src, size_t n) const
    {
      return m_device_ptr != nullptr && m_generation == gen && m_source == src && m_bytes == n;
    }

    // host side scratch area of n bytes, to prepare the image
    inline uint8_t* scratch(size_t n)
    {
      if( m_scratch.size() < n ) m_scratch.resize( n );
      return m_scratch.data();
    }

    // device memory of at least n bytes, content undefined. the buffer is not current until tag() is called.
    void* reserve(size_t n);

    // copies n bytes from host memory to the device buffer, at byte offset off
    void upload(const void* host, size_t n, size_t off = 0);

    // uploads the first n bytes of the scratch area and tags the buffer
    inline void* upload_scratch(uint64_t gen, const void* src, size_t n)
    {
      reserve( n );
      upload( m_scratch.data() , n );
      tag( gen , src , n );
      return m_device_ptr;
    }

    // true if the n bytes at byte offset off of the device buffer are equal to host memory (debug checks)
    bool matches(const void* host, size_t n, size_t off = 0) const;

    inline void tag(uint64_t gen, const void* src, size_t n) { m_generation = gen; m_source = src; m_bytes = n; }
    inline void invalidate() { m_source = nullptr; m_bytes = 0; }
    inline void* device_ptr() const { return m_device_ptr; }
    void release();

    void* m_device_ptr = nullptr;
    size_t m_capacity = 0;
    size_t m_bytes = 0;
    uint64_t m_generation = 0;
    const void* m_source = nullptr;
    std::vector<uint8_t> m_scratch;
  };

}
}
