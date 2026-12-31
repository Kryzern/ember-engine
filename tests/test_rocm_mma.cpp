// Guards the lane mapping behind the AMD MMA stand-ins without needing a GPU: it simulates a 32-lane wave.
// Build: c++ -std=c++17 -Isrc/rocm tests/test_rocm_mma.cpp
#include "ember_mma_layout.h"
#include <cstdio>
#include <cstdlib>
using namespace ember::rocm;
template<int KB> int run(){
  const int K=16*KB/2; // 16 or 32
  static int A[16][32],B[32][8]; 
  for(int r=0;r<16;r++)for(int k=0;k<K;k++)A[r][k]=rand()%15-7;
  for(int k=0;k<K;k++)for(int n=0;n<8;n++)B[k][n]=rand()%15-7;
  const int E=KB; // elements per register
  int bad=0;
  for(int lane=0;lane<32;lane++){
    int g=lane>>2; long d[4]={0,0,0,0};
    for(int t=0;t<4;t++){
      int sa=mma_a_lane(lane,t),s0=mma_b_lane(lane,t,0),s1=mma_b_lane(lane,t,1);
      for(int h=0;h<2;h++)for(int e=0;e<E;e++){
        int k=h*(K/2)+E*t+e;
        // operands as the source lane holds them
        auto a=[&](int r8){int sg=sa>>2,st=sa&3;return A[sg+r8][h*(K/2)+E*st+e];};
        auto b=[&](int s){int sg=s>>2,st=s&3;return B[h*(K/2)+E*st+e][sg];};
        (void)k;
        d[0]+=a(0)*b(s0); d[1]+=a(0)*b(s1); d[2]+=a(8)*b(s0); d[3]+=a(8)*b(s1);
      }
    }
    for(int o=0;o<4;o++){int r=g+(o>>1)*8,n=2*(lane&3)+(o&1);long ref=0;for(int k=0;k<K;k++)ref+=(long)A[r][k]*B[k][n];bad+=ref!=d[o];}
  }
  printf("m16n8k%d mismatches: %d\n",K,bad);return bad;
}
int main(){int b=0;{b+=run<2>();b+=run<4>();}return b!=0;}
