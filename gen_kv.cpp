// Minimal KV cache generator: gen_kv MODEL CONTEXT.txt OUTPUT.bin
#include "LLMEngine.h"
#include <cstdio>
#include <fstream>
#include <sstream>
int main(int argc, char** argv){
  if(argc != 4){fprintf(stderr,"usage: %s model ctx out\n",argv[0]);return 1;}
  LLMEngine e;
  LLMEngineParams p; p.n_ctx = 8192; p.n_batch = 4096; p.n_gpu_layers = 99;
  if(!e.load_model(argv[1], p)){fprintf(stderr,"load fail\n");return 2;}
  std::ifstream f(argv[2]); std::stringstream ss; ss<<f.rdbuf();
  std::string ctx = ss.str();
  fprintf(stderr,"ctx bytes=%zu\n", ctx.size());
  if(!e.save_kvcache(ctx, argv[3])){fprintf(stderr,"save fail\n");return 3;}
  fprintf(stderr,"saved to %s\n", argv[3]);
  return 0;
}
