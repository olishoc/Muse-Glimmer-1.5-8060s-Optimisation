#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
static void HCheck(hipError_t e, const char* m){if(e!=hipSuccess){std::fprintf(stderr,"%s:%s\n",m,hipGetErrorString(e));std::exit(1);}}
using v2i=int __attribute__((ext_vector_type(2)));
using v4i=int __attribute__((ext_vector_type(4)));
using v8i=int __attribute__((ext_vector_type(8)));
static constexpr int kBlock=256,kRows=128,kTokens=128,kRT=2,kTT=4;
__device__ __forceinline__ float HalfF(std::uint16_t b){return __half2float(__builtin_bit_cast(__half,b));}
// Exact packed_gemm iu8 vs iu4 over 52 back-to-back launches (real ~2-3s prefill duration)
__launch_bounds__(kBlock) __global__ void K8(const uint4* __restrict__ w,const std::uint16_t* __restrict__ sp,const std::uint16_t* __restrict__ op,float* __restrict__ y,const uint4* __restrict__ x,const float* __restrict__ xs,const float* __restrict__ xsc,int rows,int cols,int batch,int rb,int tb,int sw){
  __shared__ uint4 sc_[2][kRows], sa_[2][kTokens][2]; __shared__ float2 ssc[2][kRows]; __shared__ float ssm[2][kTokens];
  int idx=int(blockIdx.x),strip=idx/(rb*sw),wth=idx-strip*rb*sw,wd=min(sw,tb-strip*sw),first=(wth/wd)*kRows,tall=min(kRows,rows-first),tok0=(strip*sw+wth%wd)*kTokens;
  std::size_t sk=std::size_t(first)*(cols/256); w+=sk*8; sp+=sk; op+=sk;
  int tid=int(threadIdx.x),lane=tid&31,sub=lane&15,half=lane>>4,wv=tid>>5,wr=(wv>>1)*32,wt=(wv&1)*64,gs=cols/256,sts=cols/32;
  int cr=min(tid,tall-1),ar=min(tok0+tid/2,batch-1),sr=min(tok0+min(tid,127),batch-1);
  uint4 c,a; float2 s2; float sm;
  auto fe=[&](int st){int g=st/8; c=w[(std::size_t(g)*tall+cr)*8+st%8]; a=x[std::size_t(ar)*(cols/16)+st*2+(tid&1)]; if(st%8==0){s2.x=HalfF(sp[g*tall+cr]);s2.y=s2.x*HalfF(op[g*tall+cr]);sm=xs[std::size_t(sr)*gs+g];}};
  auto cm=[&](int st){if(tid<kRows)sc_[st%2][tid]=c; int t=tid/2; sa_[st%2][t][(tid&1)^(t&1)]=a; if(st%8==0){int g=st/8; if(tid<kRows)ssc[g%2][tid]=s2; if(tid<kTokens)ssm[g%2][tid]=sm;}};
  v8i acc[2][4]; float tot[2][4][8]={};
  for(int i=0;i<2;++i)for(int j=0;j<4;++j)acc[i][j]=v8i{0,0,0,0,0,0,0,0};
  fe(0);cm(0);fe(1);
  for(int st=0;st<sts;++st){__syncthreads(); if(st+1<sts)cm(st+1); if(st+2<sts)fe(st+2); __builtin_amdgcn_sched_barrier(0);
    v4i av[2][2]; for(int i=0;i<2;++i){uint4 u=sc_[st%2][wr+i*16+sub]; constexpr std::uint32_t L=0x0F0F0F0FU; av[i][0]=v4i{int(u.x&L),int((u.x>>4)&L),int(u.y&L),int((u.y>>4)&L)}; av[i][1]=v4i{int(u.z&L),int((u.z>>4)&L),int(u.w&L),int((u.w>>4)&L)};}
    for(int j=0;j<4;++j){int t=wt+j*16+sub; for(int h=0;h<2;++h){uint4 q=sa_[st%2][t][h^(t&1)]; v4i b{int(q.x),int(q.y),int(q.z),int(q.w)}; for(int i=0;i<2;++i)acc[i][j]=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false,av[i][h],true,b,acc[i][j],false);}}
    if(st%8==7){int g=st/8; float ts[4]; for(int j=0;j<4;++j)ts[j]=ssm[g%2][wt+j*16+sub]; for(int i=0;i<2;++i)for(int l=0;l<8;++l){float2 s=ssc[g%2][wr+i*16+2*l+half]; for(int j=0;j<4;++j){tot[i][j][l]=fmaf(float(acc[i][j][l]),s.x,fmaf(ts[j],s.y,tot[i][j][l]));acc[i][j][l]=0;}}}
  }
  __shared__ float so[4][16][36];
  for(int tr=0;tr<2;++tr){if((wv&1)==tr){float(*o)[36]=so[wv>>1]; for(int j=0;j<4;++j){int tk=tok0+wt+j*16; float xx=tk+sub<batch?xsc[tk+sub]:0.0F; for(int i=0;i<2;++i)for(int l=0;l<8;++l)o[sub][i*16+2*l+half]=tot[i][j][l]*xx; __builtin_amdgcn_wave_barrier(); int row=first+wr+lane; for(int t=0;t<16;++t)if(row<rows&&tk+t<batch)y[std::size_t(tk+t)*rows+row]=o[t][lane]; __builtin_amdgcn_wave_barrier();}} __syncthreads();}
}
__launch_bounds__(kBlock) __global__ void K4(const uint4* __restrict__ w,const std::uint16_t* __restrict__ sp,const std::uint16_t* __restrict__ op,float* __restrict__ y,const uint4* __restrict__ x,const float2* __restrict__ xm,int rows,int cols,int batch,int rb,int tb,int sw){
  __shared__ uint4 sc_[2][kRows][2], sa_[2][kTokens][2]; __shared__ float2 ssc[2][kRows], smt[2][kTokens];
  int idx=int(blockIdx.x),strip=idx/(rb*sw),wth=idx-strip*rb*sw,wd=min(sw,tb-strip*sw),first=(wth/wd)*kRows,tall=min(kRows,rows-first),tok0=(strip*sw+wth%wd)*kTokens;
  std::size_t sg=std::size_t(first)*(cols/256),sh=std::size_t(first)*(cols/128); w+=sg*8; sp+=sh; op+=sh;
  int tid=int(threadIdx.x),lane=tid&31,sub=lane&15,half=lane>>4,wv=tid>>5,wr=(wv>>1)*32,wt=(wv&1)*64,hs=cols/128,sts=cols/64;
  int cr=min(tid>>1,tall-1),crs=min(tid,tall-1),ch=tid&1,ar=min(tok0+(tid>>1),batch-1),sr=min(tok0+min(tid,127),batch-1);
  uint4 c,a; float2 s2,mt;
  auto fe=[&](int st){int g=st>>1; c=w[(std::size_t(st>>2)*tall+cr)*8+(st&3)*2+ch]; a=x[std::size_t(ar)*(cols/32)+st*2+ch]; if((st&1)==0){if(tid<kRows){s2.x=HalfF(sp[std::size_t(g)*tall+crs]);s2.y=s2.x*HalfF(op[std::size_t(g)*tall+crs]);} if(tid<kTokens)mt=xm[std::size_t(sr)*hs+g];}};
  auto cm=[&](int st){sc_[st&1][tid>>1][ch]=c; sa_[st&1][tid>>1][ch^((tid>>1)&1)]=a; if((st&1)==0){int g=st>>1; if(tid<kRows)ssc[g&1][tid]=s2; if(tid<kTokens)smt[g&1][tid]=mt;}};
  v8i acc[2][4]; float tot[2][4][8]={};
  for(int i=0;i<2;++i)for(int j=0;j<4;++j)acc[i][j]=v8i{0,0,0,0,0,0,0,0};
  fe(0);cm(0);fe(1);
  for(int st=0;st<sts;++st){__syncthreads(); if(st+1<sts)cm(st+1); if(st+2<sts)fe(st+2); __builtin_amdgcn_sched_barrier(0);
    v2i av[2][4]; for(int i=0;i<2;++i){uint4 w0=sc_[st&1][wr+i*16+sub][0],w1=sc_[st&1][wr+i*16+sub][1]; av[i][0]=v2i{int(w0.x),int(w0.y)}; av[i][1]=v2i{int(w0.z),int(w0.w)}; av[i][2]=v2i{int(w1.x),int(w1.y)}; av[i][3]=v2i{int(w1.z),int(w1.w)};}
    for(int j=0;j<4;++j){int t=wt+j*16+sub; uint4 q0=sa_[st&1][t][0^(t&1)],q1=sa_[st&1][t][1^(t&1)]; v2i b[4]={{int(q0.x),int(q0.y)},{int(q0.z),int(q0.w)},{int(q1.x),int(q1.y)},{int(q1.z),int(q1.w)}}; for(int h=0;h<4;++h)for(int i=0;i<2;++i)acc[i][j]=__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false,av[i][h],true,b[h],acc[i][j],false);}
    if((st&1)==1){int g=st>>1; float2 tm[4]; for(int j=0;j<4;++j)tm[j]=smt[g&1][wt+j*16+sub]; for(int i=0;i<2;++i)for(int l=0;l<8;++l){float2 s=ssc[g&1][wr+i*16+2*l+half]; for(int j=0;j<4;++j){float d=fmaf(float(acc[i][j][l]),s.x,tm[j].x*s.y); tot[i][j][l]=fmaf(d,tm[j].y,tot[i][j][l]); acc[i][j][l]=0;}}}
  }
  __shared__ float so[4][16][36];
  for(int tr=0;tr<2;++tr){if((wv&1)==tr){float(*o)[36]=so[wv>>1]; for(int j=0;j<4;++j){int tk=tok0+wt+j*16; for(int i=0;i<2;++i)for(int l=0;l<8;++l)o[sub][i*16+2*l+half]=tot[i][j][l]; __builtin_amdgcn_wave_barrier(); int row=first+wr+lane; for(int t=0;t<16;++t)if(row<rows&&tk+t<batch)y[std::size_t(tk+t)*rows+row]=o[t][lane]; __builtin_amdgcn_wave_barrier();}} __syncthreads();}
}
int main(int argc, char** argv){
  bool use4 = argc > 1 && argv[1][0] == '4';
  int R=39936,C=6656,M=2048,rb=R/128,tb=M/128;
  uint4 *dw,*dx; std::uint16_t *dsc,*dof; float *dy,*dxs,*dxsc; float2 *dmt;
  HCheck(hipMalloc(&dw,std::size_t(R)*(C/32)*16),"w"); HCheck(hipMalloc(&dx,std::size_t(M)*(C/16)*16),"x");
  HCheck(hipMalloc(&dsc,std::size_t(R)*(C/128)*2),"sc"); HCheck(hipMalloc(&dof,std::size_t(R)*(C/128)*2),"of");
  HCheck(hipMalloc(&dy,std::size_t(M)*R*4),"y"); HCheck(hipMalloc(&dxs,std::size_t(M)*(C/256)*4),"xs");
  HCheck(hipMalloc(&dxsc,std::size_t(M)*4),"xsc"); HCheck(hipMalloc(&dmt,std::size_t(M)*(C/128)*8),"mt");
  HCheck(hipMemset(dw,0x35,std::size_t(R)*(C/32)*16),"mw"); HCheck(hipMemset(dx,0x12,std::size_t(M)*(C/16)*16),"mx");
  HCheck(hipMemset(dsc,0x38,std::size_t(R)*(C/128)*2),"msc"); HCheck(hipMemset(dof,0,std::size_t(R)*(C/128)*2),"mof");
  HCheck(hipMemset(dxs,0,std::size_t(M)*(C/256)*4),"mxs"); HCheck(hipMemset(dxsc,0x3c,std::size_t(M)*4),"mxsc");
  HCheck(hipMemset(dmt,0,std::size_t(M)*(C/128)*8),"mmt");
  hipEvent_t e0,e1; HCheck(hipEventCreate(&e0),"e0"); HCheck(hipEventCreate(&e1),"e1");
  double flops=2.0*double(R)*double(C)*double(M);
  for(int i=0;i<52;++i){
    HCheck(hipEventRecord(e0),"r0");
    if(use4) K4<<<rb*tb,kBlock>>>(dw,dsc,dof,dy,dx,dmt,R,C,M,rb,tb,2);
    else K8<<<rb*tb,kBlock>>>(dw,dsc,dof,dy,dx,dxs,dxsc,R,C,M,rb,tb,2);
    HCheck(hipEventRecord(e1),"r1"); HCheck(hipEventSynchronize(e1),"s1");
    float ms; HCheck(hipEventElapsedTime(&ms,e0,e1),"el");
    if(i<5 || i%10==0 || i==51) std::printf("iter %2d: %6.2f ms (%5.2f TOPS)\n",i,ms,flops/(ms*1e-3)/1e12);
    std::fflush(stdout);
  }
  return 0;
}
