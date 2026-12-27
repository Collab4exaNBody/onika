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

// Device mirror : device memory of an arena that was uploaded and then lost all its live blocks.
//   1. fills two arenas with blocks, uploads, compares the device side
//   2. releases every block of the second arena, uploads : its device memory must be given back ;
//      a device side write to a remaining block must come back to the host
//   3. allocates again, into the arena without device memory, uploads : it must get device memory again
//   4. releases everything, uploads : no device memory left ; one more block and upload
// Run it as is, and with ONIKA_HIP_DEVICE_MIRROR_CHECK=1. Exit code 0 and "PASS" on success.
// DEVICE_MIRROR_TEST_SYNCED_CORRUPT=device|host (with ONIKA_HIP_DEVICE_MIRROR_CHECK=1) : in step 2, while both sides are
// valid, one byte is changed on that side behind the back of the mirror : the check must abort the run.

#include <onika/cuda/cuda.h>
#include <onika/cuda/cuda_context.h>
#include <onika/memory/allocator.h>
#include <onika/memory/device_mirror.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#ifdef ONIKA_HIP_VERSION

using onika::memory::DeviceMirror;
using onika::memory::GenericHostAllocator;
using onika::memory::HostAllocationPolicy;

static const size_t BLOCK = 1048576;
static int g_errors = 0;

#define EXPECT(cond,...) do { if( !(cond) ) { ++g_errors; std::printf("FAILED line %d : %s : ",__LINE__,#cond); std::printf(__VA_ARGS__); std::printf("\n"); } } while(0)

struct Block { uint8_t* ptr = nullptr; uint32_t id = 0; uint32_t gen = 0; };

static inline uint64_t pattern(uint32_t id, uint32_t gen, size_t i) { return ( uint64_t(id) << 40 ) ^ ( uint64_t(gen) << 32 ) ^ ( i * 2654435761ull ); }

static void fill(Block & b, uint32_t gen)
{
  b.gen = gen;
  for(size_t i=0;i<BLOCK;i+=8) { const uint64_t v = pattern(b.id,gen,i); std::memcpy( b.ptr+i , &v , 8 ); }
}

static bool host_matches(const Block & b)
{
  for(size_t i=0;i<BLOCK;i+=8) { const uint64_t v = pattern(b.id,b.gen,i); if( std::memcmp( b.ptr+i , &v , 8 ) != 0 ) return false; }
  return true;
}

// number of blocks whose device side differs from the host side, or that have no device side
static size_t device_mismatches(const std::vector<Block> & blocks)
{
  const auto ranges = DeviceMirror::ranges();
  std::vector<uint8_t> tmp( BLOCK );
  size_t bad = 0;
  ONIKA_CU_CHECK_ERRORS( hipDeviceSynchronize() );
  for(const auto & b : blocks)
  {
    uint8_t* dev = DeviceMirror::translate( ranges , b.ptr );
    if( dev == b.ptr ) { ++bad; continue; }
    ONIKA_CU_CHECK_ERRORS( hipMemcpy( tmp.data() , dev , BLOCK , hipMemcpyDeviceToHost ) );
    for(size_t i=0;i<BLOCK;i+=8) { const uint64_t v = pattern(b.id,b.gen,i); if( std::memcmp( tmp.data()+i , &v , 8 ) != 0 ) { ++bad; break; } }
  }
  return bad;
}

static double device_free_mb()
{
  size_t f = 0 , t = 0;
  ONIKA_CU_CHECK_ERRORS( hipMemGetInfo( &f , &t ) );
  return f / 1048576.0;
}

static void show(const char* what)
{
  const auto ranges = DeviceMirror::ranges();
  size_t bytes = 0; for(const auto & r : ranges) bytes += r.size;
  std::printf("%-52s : %zu arenas with device memory, %zu MB ; device free %.0f MB ; generation %llu\n", what, ranges.size(), bytes>>20, device_free_mb(), (unsigned long long) DeviceMirror::generation() );
  std::fflush(stdout);
}

int main()
{
  onika::cuda::CudaContext::set_global_gpu_enable( true );
  int n_gpus = 0;
  if( ONIKA_CU_GET_DEVICE_COUNT(&n_gpus) != hipSuccess || n_gpus < 1 ) { std::printf("no GPU found : SKIPPED\n"); return 0; }
  GenericHostAllocator::set_cuda_enabled( true );
  GenericHostAllocator::set_gpu_memory_mode( onika::memory::GpuMemoryMode::MIRROR );
  GenericHostAllocator alloc { HostAllocationPolicy::CUDA_HOST };
  alloc.set_device_mirrored( true );
  if( ! alloc.device_mirrored() ) { std::printf("device mirror not enabled : SKIPPED\n"); return 0; }
  const char* lo = std::getenv("ONIKA_HIP_DEVICE_MIRROR_LIVE_ONLY");
  const bool releases = ! ( lo != nullptr && lo[0] == '0' );
  std::printf("device mirror release test : check %s , releases %s\n", DeviceMirror::check_enabled() ? "on" : "off" , releases ? "expected" : "not expected (ONIKA_HIP_DEVICE_MIRROR_LIVE_ONLY=0)" );

  // 1. two arenas (64 MB, then 128 MB) : 150 blocks of 1 MB, served as 1.125 MB blocks
  const size_t N = 150;
  std::vector<Block> blocks( N );
  uint32_t next_id = 0;
  for(auto & b : blocks) { b.ptr = reinterpret_cast<uint8_t*>( alloc.allocate( BLOCK , 64 ) ); b.id = next_id++; fill( b , 1 ); }
  const double free0 = device_free_mb();
  EXPECT( DeviceMirror::device_acquire(false) , "device_acquire" );
  show("1. two arenas uploaded");
  auto ranges = DeviceMirror::ranges();
  EXPECT( ranges.size() == 2 , "%zu arenas with device memory, 2 expected" , ranges.size() );
  EXPECT( device_mismatches(blocks) == 0 , "device side differs after the first upload" );
  if( ranges.size() != 2 ) { std::printf("cannot go on\nFAIL\n"); return 1; }
  const double free1 = device_free_mb();

  // 2. every block of the arena that holds the last block is released
  size_t victim = 0;
  for(size_t i=0;i<ranges.size();i++) if( blocks.back().ptr >= ranges[i].host && blocks.back().ptr < ranges[i].host + ranges[i].size ) victim = i;
  const auto vr = ranges[victim];
  DeviceMirror::host_write();
  std::vector<Block> kept;
  size_t n_released = 0;
  for(auto & b : blocks)
  {
    if( b.ptr >= vr.host && b.ptr < vr.host + vr.size ) { alloc.deallocate( b.ptr , BLOCK ); ++ n_released; }
    else { fill( b , 2 ); kept.push_back( b ); }
  }
  std::printf("   released %zu blocks, the whole content of a %zu MB arena ; %zu blocks kept\n", n_released, vr.size>>20, kept.size());
  EXPECT( n_released > 0 && ! kept.empty() , "blocks not spread over two arenas" );
  EXPECT( DeviceMirror::device_acquire(true) , "device_acquire" );
  show("2. upload after the release");
  ranges = DeviceMirror::ranges();
  const double free2 = device_free_mb();
  if( releases )
  {
    EXPECT( ranges.size() == 1 , "%zu arenas with device memory, 1 expected" , ranges.size() );
    EXPECT( ranges.size() == 1 && ranges[0].host != vr.host , "the arena without live block kept its device memory" );
    EXPECT( free2 >= free1 + 0.75 * ( vr.size >> 20 ) , "device free memory %.0f MB -> %.0f MB, the %zu MB of the arena did not come back" , free1 , free2 , vr.size>>20 );
  }
  else EXPECT( ranges.size() == 2 , "%zu arenas with device memory, 2 expected" , ranges.size() );
  EXPECT( device_mismatches(kept) == 0 , "device side differs after the release" );
  // the device side is the valid one : write there, read on the host
  ONIKA_CU_CHECK_ERRORS( hipMemset( DeviceMirror::translate( ranges , kept[0].ptr ) , 0x5A , BLOCK ) );
  ONIKA_CU_CHECK_ERRORS( hipDeviceSynchronize() );
  DeviceMirror::host_read();
  { size_t n = 0; for(size_t i=0;i<BLOCK;i++) if( kept[0].ptr[i] != 0x5A ) ++n; EXPECT( n == 0 , "%zu bytes written on the device did not come back to the host" , n ); }
  for(size_t i=1;i<kept.size();i++) if( ! host_matches(kept[i]) ) { EXPECT( false , "host side of block %u changed by the download" , kept[i].id ); break; }
  if( const char* c = std::getenv("DEVICE_MIRROR_TEST_SYNCED_CORRUPT") )
  {
    if( ! DeviceMirror::check_enabled() ) { std::printf("DEVICE_MIRROR_TEST_SYNCED_CORRUPT needs ONIKA_HIP_DEVICE_MIRROR_CHECK=1 : SKIPPED\n"); return 0; }
    Block & b = kept[ kept.size() / 2 ];
    if( c[0] == 'd' ) { ONIKA_CU_CHECK_ERRORS( hipMemset( DeviceMirror::translate( ranges , b.ptr ) + BLOCK/2 , 0xA5 , 1 ) ); ONIKA_CU_CHECK_ERRORS( hipDeviceSynchronize() ); }
    else b.ptr[BLOCK/2] ^= 0x01;
    std::printf("   one byte changed on the %s side of block %u while both sides are valid : the check must stop the run now\n", c[0]=='d' ? "device" : "host" , b.id ); std::fflush(stdout);
    DeviceMirror::host_write();
    std::printf("FAIL : the change was not detected\n");
    return 2;
  }

  // 3. blocks again, in the arena that has no device memory anymore
  DeviceMirror::host_write();
  fill( kept[0] , 3 );
  size_t n_in_victim = 0;
  for(size_t i=0;i<n_released;i++)
  {
    Block b; b.ptr = reinterpret_cast<uint8_t*>( alloc.allocate( BLOCK , 64 ) ); b.id = next_id++; fill( b , 3 );
    if( b.ptr >= vr.host && b.ptr < vr.host + vr.size ) ++ n_in_victim;
    kept.push_back( b );
  }
  EXPECT( n_in_victim == n_released , "%zu of %zu new blocks reuse the released arena" , n_in_victim , n_released );
  EXPECT( DeviceMirror::device_acquire(false) , "device_acquire" );
  show("3. upload after new blocks in the released arena");
  ranges = DeviceMirror::ranges();
  EXPECT( ranges.size() == 2 , "%zu arenas with device memory, 2 expected" , ranges.size() );
  EXPECT( device_mismatches(kept) == 0 , "device side differs after the arena got device memory again" );

  // 4. nothing left, then one block
  DeviceMirror::host_write();
  for(auto & b : kept) alloc.deallocate( b.ptr , BLOCK );
  kept.clear();
  EXPECT( DeviceMirror::device_acquire(true) , "device_acquire" );
  show("4. upload with no live block");
  ranges = DeviceMirror::ranges();
  if( releases )
  {
    EXPECT( ranges.empty() , "%zu arenas with device memory, 0 expected" , ranges.size() );
    // free0 was read before the runtime took its own share of the device memory : free1 is the reference
    EXPECT( device_free_mb() >= free1 + 0.75 * 192.0 , "device free memory %.0f MB, %.0f MB with both arenas, %.0f MB before the first upload" , device_free_mb() , free1 , free0 );
  }
  DeviceMirror::host_read();
  DeviceMirror::host_write();
  { Block b; b.ptr = reinterpret_cast<uint8_t*>( alloc.allocate( BLOCK , 64 ) ); b.id = next_id++; fill( b , 4 ); kept.push_back( b ); }
  EXPECT( DeviceMirror::device_acquire(true) , "device_acquire" );
  show("   one block, upload");
  ranges = DeviceMirror::ranges();
  EXPECT( ranges.size() == ( releases ? 1 : 2 ) , "%zu arenas with device memory" , ranges.size() );
  EXPECT( device_mismatches(kept) == 0 , "device side differs for the last block" );
  DeviceMirror::host_write();
  EXPECT( host_matches(kept[0]) , "host side of the last block changed" );
  alloc.deallocate( kept[0].ptr , BLOCK );

  std::printf( g_errors == 0 ? "PASS\n" : "FAIL (%d)\n" , g_errors );
  return g_errors == 0 ? 0 : 1;
}

#else

int main()
{
  std::printf("device mirror needs a HIP device : SKIPPED\n");
  return 0;
}

#endif
