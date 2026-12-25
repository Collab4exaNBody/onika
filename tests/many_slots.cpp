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

// The slot storage of an operator grows as needed (slots used to be stored in fixed arrays of 128 entries,
// overflowing silently in release builds). A batch exposes the unresolved inputs and the outputs of all its nested
// operators, so a batch of N boolean_or operators, each rebound to its own names, has 2N inputs and N outputs, and the
// global operator that provides the 2N values has 2N outputs (each result drives a conditional batch, so that the
// operators are not removed as unused). With N = 150, every one of these exceeds 128.

#include <onika/scg/operator.h>
#include <onika/scg/operator_slot.h>
#include <onika/app/api.h>

#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace onika::scg;

static int g_failures = 0;

#define CHECK(cond) do { if( !(cond) ) { std::printf("FAILED line %d: %s\n", __LINE__, #cond); ++ g_failures; } } while(0)

static constexpr int N = 150;
static inline bool a_value(int i) { return i % 3 == 0; }
static inline bool b_value(int i) { return i % 5 == 0; }

int main(int argc, char* argv[])
{
  const char* input = "many_slots_test.msp";
  {
    std::ofstream f( input );
    f << "global:\n";
    for(int i=0;i<N;i++) f << "  a" << i << ": " << (a_value(i)?"true":"false") << "\n"
                           << "  b" << i << ": " << (b_value(i)?"true":"false") << "\n";
    // each result is used as a condition (an operator whose outputs reach no sink or condition would be removed)
    for(int i=0;i<N;i++) f << "or" << i << ": { rebind: { in1: a" << i << ", in2: b" << i << ", result: r" << i << " }, body: [ boolean_or ] }\n"
                           << "use" << i << ": { condition: r" << i << ", body: [ message: { mesg: \"\", endl: false } ] }\n";
    f << "wide: [";
    for(int i=0;i<N;i++) f << (i>0?", ":" ") << "or" << i << ", use" << i;
    f << " ]\n"
         "simulation: [ global, wide ]\n";
  }

  std::vector<std::string> args = { argv[0], input };
  auto app = onika::app::init( args );
  CHECK( app->get_error_code() < 0 );
  if( app->get_error_code() >= 0 ) { std::remove( input ); return 1; }

  OperatorNode* global = app->node("simulation.global");
  OperatorNode* wide = app->node("simulation.wide");
  CHECK( global != nullptr && wide != nullptr );
  if( global == nullptr || wide == nullptr ) { std::remove( input ); return 1; }
  CHECK( global->out_slot_count() >= 2*N );
  CHECK( wide->in_slot_count() >= 2*N );
  CHECK( wide->out_slot_count() >= N );

  // every input of the batch is fed by the global value of the same name
  for(int i=0;i<N;i++)
  {
    for(const std::string& k : { "a"+std::to_string(i) , "b"+std::to_string(i) })
    {
      OperatorSlotBase* in = wide->in_slot( k );
      CHECK( in != nullptr && in->input() == global->out_slot( k ) );
    }
  }

  onika::app::run( app );

  for(int i=0;i<N;i++)
  {
    OperatorSlotBase* r = wide->out_slot( "r"+std::to_string(i) );
    CHECK( r != nullptr && r->has_value() );
    if( r != nullptr && r->has_value() ) { CHECK( *r->output_value_pointer<bool>() == ( a_value(i) || b_value(i) ) ); }
  }

  onika::app::end( app );
  std::remove( input );
  std::printf( "many_slots: %s (%d failure%s)\n", g_failures==0 ? "OK" : "FAILED", g_failures, g_failures==1 ? "" : "s" );
  return g_failures == 0 ? 0 : 1;
}
