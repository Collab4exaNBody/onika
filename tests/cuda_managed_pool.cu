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
// Test of the pool of managed memory blocks on CUDA devices (ONIKA_CUDA_MANAGED_PLACEMENT, see src/cuda/allocator.cpp) :
//   1. blocks allocated before the device is known, released after
//   2. OpenMP threads allocate, fill, check and release blocks of random sizes and alignments, some larger than the pool limit
//   3. a kernel modifies every block in place, the host checks the result
//   4. releases everything, and allocates again
// Run it with ONIKA_CUDA_MANAGED_PLACEMENT=device, pool and migration, and a small ONIKA_CUDA_MANAGED_ARENA_MB=16 so that arenas
// are given back. Exit code 0 and "PASS" on success.

#include <onika/cuda/cuda.h>
#include <onika/cuda/cuda_context.h>
#include <onika/cuda/cuda_error.h>
#include <onika/memory/allocator.h>

#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

#if defined(ONIKA_CUDA_VERSION) && ! defined(ONIKA_HIP_VERSION)

using onika::memory::GenericHostAllocator;
using onika::memory::HostAllocationPolicy;

struct Block { uint32_t* ptr; size_t n; size_t align; uint32_t seed; };

__global__ void add_one(const Block* blocks, int n)
{
  for(int b=blockIdx.x ; b<n ; b+=gridDim.x) for(size_t i=threadIdx.x ; i<blocks[b].n ; i+=blockDim.x) blocks[b].ptr[i] += 1;
}

static size_t g_errors = 0;

static Block new_block(const GenericHostAllocator & alloc, std::mt19937 & rng)
{
  Block b;
  b.n = ( rng() % 200 == 0 ) ? 1200000 + rng() % 1000 : 1 + rng() % ( size_t(1) << ( 1 + rng() % 13 ) );
  b.align = size_t(8) << ( rng() % 7 );
  b.seed = rng();
  b.ptr = reinterpret_cast<uint32_t*>( alloc.allocate( b.n * 4 , b.align ) );
  if( reinterpret_cast<uintptr_t>(b.ptr) % b.align != 0 ) { _Pragma("omp atomic") ++ g_errors; }
  for(size_t i=0;i<b.n;i++) b.ptr[i] = b.seed + i;
  return b;
}

static void check_block(const Block & b, uint32_t added)
{
  for(size_t i=0;i<b.n;i++) if( b.ptr[i] != uint32_t( b.seed + i + added ) ) { _Pragma("omp atomic") ++ g_errors; return; }
}

int main()
{
  static constexpr int N = 20000;
  const GenericHostAllocator alloc { HostAllocationPolicy::CUDA_HOST };
  std::vector<Block> blocks( N );
  std::mt19937 rng0( 1 );
  for(int i=0;i<100;i++) blocks[i] = new_block( alloc , rng0 );

  int n_gpus = 0;
  ONIKA_CU_CHECK_ERRORS( ONIKA_CU_GET_DEVICE_COUNT( & n_gpus ) );
  ONIKA_CU_CHECK_ERRORS( ONIKA_CU_SET_DEVICE( n_gpus - 1 ) );
  GenericHostAllocator::set_managed_memory_device( n_gpus - 1 );

# pragma omp parallel
  {
    std::mt19937 rng( 12345 );
#   pragma omp for schedule(static)
    for(int i=100;i<N;i++) { rng.seed( i ); blocks[i] = new_block( alloc , rng ); }
  }

  for(uint32_t pass=0 ; pass<5 ; pass++)
  {
    Block* list = reinterpret_cast<Block*>( alloc.allocate( N * sizeof(Block) , 64 ) );
    for(int i=0;i<N;i++) list[i] = blocks[i];
    add_one<<<1024,64>>>( list , N );
    ONIKA_CU_CHECK_ERRORS( ONIKA_CU_DEVICE_SYNCHRONIZE() );
    alloc.deallocate( list , N * sizeof(Block) );
    // checks all blocks, and replaces one out of three
#   pragma omp parallel for schedule(dynamic,16)
    for(int i=0;i<N;i++)
    {
      std::mt19937 rng( 100000 * ( pass + 1 ) + i );
      check_block( blocks[i] , 1 );
      if( i % 3 == 0 ) { alloc.deallocate( blocks[i].ptr , blocks[i].n * 4 ); blocks[i] = new_block( alloc , rng ); }
      else for(size_t k=0;k<blocks[i].n;k++) blocks[i].ptr[k] -= 1;
    }
  }

# pragma omp parallel for schedule(dynamic,16)
  for(int i=0;i<N;i++) { check_block( blocks[i] , 0 ); alloc.deallocate( blocks[i].ptr , blocks[i].n * 4 ); }
  for(int i=0;i<1000;i++) { blocks[i] = new_block( alloc , rng0 ); }
  for(int i=0;i<1000;i++) { check_block( blocks[i] , 0 ); alloc.deallocate( blocks[i].ptr , blocks[i].n * 4 ); }

  std::printf( "%s : %zu errors\n" , g_errors == 0 ? "PASS" : "FAIL" , g_errors );
  return g_errors == 0 ? 0 : 1;
}

#else
int main() { std::printf("PASS : CUDA only\n"); return 0; }
#endif
