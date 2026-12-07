// Compile PShader as ps_5_0, with CASE selecting the fixture.
#ifndef CASE
#define CASE 0
#endif
uint FramePattern:register(b0); uint FrameIterations:register(b1); 

#if CASE == 0 // counter
uint PShader(float4 pos:SV_POSITION):SV_TARGET {uint value=0;for(uint i=0;i<FrameIterations;++i)++value;return FramePattern & (value|~FrameIterations);}
#elif CASE == 1 // counter_value
uint PShader(float4 pos:SV_POSITION):SV_TARGET {uint value=0;for(uint i=0;i<FrameIterations;++i)++value;return value;}
#elif CASE == 2 // ordinary
uint PShader(float4 pos:SV_POSITION):SV_TARGET {return FramePattern ^ FrameIterations;}
#elif CASE == 3 // nonzero_start
uint PShader(float4 pos:SV_POSITION):SV_TARGET {uint value=1;for(uint i=1;i<FrameIterations;++i)++value;return value;}
#elif CASE == 4 // signed
uint PShader(float4 pos:SV_POSITION):SV_TARGET {int value=0;for(int i=0;i<(int)FrameIterations;++i)++value;return value;}
#elif CASE == 5 // step_two
uint PShader(float4 pos:SV_POSITION):SV_TARGET {uint value=0;for(uint i=0;i<FrameIterations;i+=2)value+=2;return value;}
#elif CASE == 6 // sum
uint PShader(float4 pos:SV_POSITION):SV_TARGET {uint value=0;for(uint i=0;i<FrameIterations;++i)value+=i;return value;}
#elif CASE == 7 // uav_store
RWStructuredBuffer<uint> Data:register(u1); uint PShader(float4 pos:SV_POSITION):SV_TARGET {uint value=0;for(uint i=0;i<FrameIterations;++i){Data[i]=i;++value;}return value;}
#elif CASE == 8 // conditional_work
uint PShader(float4 pos:SV_POSITION):SV_TARGET {uint value=0;for(uint i=0;i<FrameIterations;++i)if(i&1)++value;return value;}
#elif CASE == 9 // early_exit
uint PShader(float4 pos:SV_POSITION):SV_TARGET {uint value=0;for(uint i=0;i<FrameIterations;++i){if(i==17)break;++value;}return value;}
#endif
