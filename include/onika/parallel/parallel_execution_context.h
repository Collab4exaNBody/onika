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

#include <onika/cuda/device_storage.h>
#include <onika/cuda/cuda_context.h>
#include <onika/cuda/cuda.h>
#include <onika/cuda/cuda_error.h>
#include <onika/memory/allocator.h>

#include <onika/parallel/constants.h>
#include <onika/parallel/parallel_execution_space.h>
#include <onika/parallel/parallel_data_access.h>
#include <onika/parallel/constants.h>
#include <onika/flat_tuple.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>

namespace onika
{

  namespace parallel
  {

    struct HostKernelExecutionScratch
    {
      static constexpr size_t SCRATCH_BUFFER_SIZE = 1024; // total device side temporary buffer
      static constexpr size_t MAX_FUNCTOR_SIZE = SCRATCH_BUFFER_SIZE - sizeof( unsigned long long );
      static constexpr size_t MAX_FUNCTOR_ALIGNMENT = onika::memory::DEFAULT_ALIGNMENT;
      alignas(MAX_FUNCTOR_ALIGNMENT) char functor_data[MAX_FUNCTOR_SIZE];
      unsigned long long functor_data_size;
      inline size_t available_data_bytes() const { return MAX_FUNCTOR_SIZE - functor_data_size; }
      inline char* available_data_ptr() { return functor_data + functor_data_size; }
      inline void append_functor_data(const void* ptr, size_t n) { std::memcpy(available_data_ptr(),ptr,n); functor_data_size+=n; }
      inline char* alloc_functor_data(size_t n) { char* alloc_ptr=available_data_ptr(); functor_data_size+=n; return alloc_ptr; }
    };

    static_assert( sizeof(HostKernelExecutionScratch) == HostKernelExecutionScratch::SCRATCH_BUFFER_SIZE );

    struct GPUKernelExecutionScratch
    {
      static constexpr size_t SCRATCH_BUFFER_SIZE = 1024; // total device side temporary buffer
      static constexpr size_t MAX_COUNTERS = 8; // only 1 counter used so far, others are reserved for future use
      static constexpr size_t MAX_RETURN_SIZE = SCRATCH_BUFFER_SIZE - MAX_COUNTERS * sizeof(unsigned long long);
      static constexpr unsigned int WORKSTEALING_COUNTER = 0;
      unsigned long long int counters[MAX_COUNTERS];
      char return_data[MAX_RETURN_SIZE];
    };

    static_assert( sizeof(GPUKernelExecutionScratch) == GPUKernelExecutionScratch::SCRATCH_BUFFER_SIZE );

    struct ParallelExecutionContext;

    struct ParallelExecutionCallback
    {
      void(*m_func)(void*) = nullptr;
      void *m_data = nullptr;
      inline bool is_null() const { return m_func==nullptr; }
      inline void execute() const { if(m_func!=nullptr) (*m_func)(m_data); }
    };

    struct ParallelExecutionFinalize
    {
      void(*m_func)(ParallelExecutionContext*,void*) = nullptr;
      void *m_data = nullptr;
    };

    struct ParallelExecutionQueue;
    struct ParallelExecutionStream;

    struct ParallelExecutionContext
    {
      enum ExecutionTarget
      {
        EXECUTION_TARGET_OPENMP ,
        EXECUTION_TARGET_CUDA
      };

      // GPU device context, null if non device available for parallel execution
      onika::cuda::CudaContext* m_cuda_ctx = nullptr;

      // default queue for scheduling of immediate execution when parallel operation is not pushed onto any existing queue
      ParallelExecutionQueue* m_default_queue = nullptr;

      // execution stream this operation is executing (i.e. has been scheduled) in
      // this is set only after current operations has been scheduled
      ParallelExecutionStream* m_stream = nullptr;

      // allows chaining, for stream queues
      ParallelExecutionContext* m_next = nullptr;

      // keep track of creation site
      const char* m_tag = nullptr;
      const char* m_sub_tag = nullptr;

      // device side scratch memory for counters, return_data and functor_data
      onika::cuda::CudaDeviceStorage<GPUKernelExecutionScratch> m_cuda_scratch;
      HostKernelExecutionScratch m_host_scratch;

      // optional data access description. empty set means no data description (backward compatibility mode) and thus no implicit task overlapping nor deferred scheduling is allowed
      ParallelDataAccessVector m_data_access;

      // additional information about what to do before/after kernel execution
      ParallelExecutionCallback m_execution_end_callback = {};
      ParallelExecutionFinalize m_finalize = {};
      const void * m_return_data_input = nullptr;
      void * m_return_data_output = nullptr; // where to copy back kernel results (number of bytes retrurned is m_return_data_size)

      // OpenMP preferred scheduling method
      OMPScheduling m_omp_sched = OMP_SCHED_DYNAMIC;
      
      // execution target : OpenMP or Cuda
      ExecutionTarget m_execution_target = EXECUTION_TARGET_OPENMP;

     // number of bytes returned, and copied-back from GPU kernel
      uint16_t m_return_data_size = 0;
      
      // preferred number of threads per block for GPU kernels
      uint16_t m_block_threads = ONIKA_CU_MAX_THREADS_PER_BLOCK;

      // lane, i.e. index of execution stream this operation is executing on
      int16_t m_lane = UNDEFINED_EXECUTION_LANE;

      // desired number of OpenMP tasks.
      // m_omp_num_tasks == 0 means no task (opens and then close its own parallel region).
      // if m_omp_num_tasks > 0, assume we're in a parallel region running on a single thread (parallel->single/master->taskgroup),
      // thus uses taskloop construcut underneath
      uint16_t m_omp_num_tasks = 0;

      // GPU kernel preferred block size and grid dimension
      onikaDim3_t m_block_size = { m_block_threads , 1 , 1 };
      onikaDim3_t m_grid_size = { 0, 0, 0 }; // =0 means that grid size will adapt to number of tasks and workstealing is deactivated. >0 means fixed grid size with workstealing based load balancing

      // executuion profiling
      onikaEvent_t m_start_evt = nullptr;
      onikaEvent_t m_stop_evt = nullptr;
      double m_total_cpu_execution_time = 0.0;
      double m_total_gpu_execution_time = 0.0;

      // Tells if device side scratch space, mainly used for internal counters,
      // should be reset to 0 prior to execution
      bool m_reset_counters = false;

      void initialize_stream_events();
      void reset();
      ~ParallelExecutionContext();
      bool has_gpu_context() const;
      void init_device_scratch();

      // device side return_data ptr
      void* get_device_return_data_ptr();

      // sets the return_data initialization input. pointer must be valid until execution has ended
      void set_return_data_input( const void* ptr, size_t sz );

      // sets the host pointer receiving return_data after execution has completed
      void set_return_data_output( void* ptr, size_t sz );

      // GPU device context, or nullptr if node device available
      onika::cuda::CudaContext* gpu_context() const;

      const char* tag() const;
      const char* sub_tag() const;

      // convivnience templates
      template<class T> inline void set_return_data_input( const T* init_value )
      {
        static_assert( sizeof(T) <= GPUKernelExecutionScratch::MAX_RETURN_SIZE , "return type size too large" );
        set_return_data_input( init_value , sizeof(T) );
      }
      template<class T> inline void set_return_data_output( T* result )
      {
        static_assert( sizeof(T) <= GPUKernelExecutionScratch::MAX_RETURN_SIZE , "return type size too large" );
        set_return_data_output( result , sizeof(T) );
      }

      // callback trampoline function
      static void execution_end_callback( onikaStream_t stream,  onikaError_t status, void*  userData );

      // ============ global configuration variables ===============
      static int s_parallel_task_core_mult;
      static int s_parallel_task_core_add;
      static int s_gpu_sm_mult; // if -1, s_parallel_task_core_mult is used
      static int s_gpu_sm_add;  // if -1, s_parallel_task_core_add is used instead
      static int s_gpu_block_size;
      static onikaDim3_t s_gpu_block_dims;
      static size_t s_gpu_max_launch_threads; // 1D launches with more threads are split

      static inline int parallel_task_core_mult() { return s_parallel_task_core_mult; }
      static inline int parallel_task_core_add() { return s_parallel_task_core_add; }
      static inline int gpu_sm_mult() { return ( s_gpu_sm_mult >= 0 ) ? s_gpu_sm_mult : parallel_task_core_mult() ; }
      static inline int gpu_sm_add() { return ( s_gpu_sm_add >= 0 ) ? s_gpu_sm_add : parallel_task_core_add() ; }
      static inline int gpu_block_size() { return  s_gpu_block_size; }
      static inline onikaDim3_t gpu_block_dims() { return  s_gpu_block_dims; }

      // Maximum number of blocks in one dimension of a GPU launch. HIP: blocks x threads per block must fit in 32 bits;
      // nothing reports a larger launch, the results are wrong (seen on MI355X). Cuda and HIP: at most 2^31-1 blocks,
      // Cuda: at most 65535 blocks in the y and z dimensions.
      static inline constexpr size_t GPU_MAX_LAUNCH_THREADS = std::numeric_limits<uint32_t>::max();
#     ifdef ONIKA_HIP_VERSION
      static inline constexpr size_t GPU_MAX_LAUNCH_BLOCKS_YZ = std::numeric_limits<int32_t>::max();
#     else
      static inline constexpr size_t GPU_MAX_LAUNCH_BLOCKS_YZ = 65535;
#     endif
      static inline size_t gpu_max_launch_blocks(size_t block_threads , bool x_dimension = true)
      {
        const size_t n = s_gpu_max_launch_threads / std::max( block_threads , size_t(1) );
        return std::clamp( n , size_t(1) , x_dimension ? size_t(std::numeric_limits<int32_t>::max()) : GPU_MAX_LAUNCH_BLOCKS_YZ );
      }
    };

    // function to append a parallele execution list at the end
    inline ParallelExecutionContext* pec_list_append(ParallelExecutionContext* l, ParallelExecutionContext* pec)
    {
      if( l == nullptr ) return pec;
      auto * el = l;
      while( el->m_next != nullptr ) el = el->m_next;
      el->m_next = pec;
      return l;
    }

  }

}

