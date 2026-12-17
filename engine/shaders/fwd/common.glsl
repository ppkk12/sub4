// Shared interface of all forward-pass kernels. One descriptor set layout for everything:
//   0 W  weights (a Ping-Pong layer slot or a block of the hot-expert pool), read only
//   1 A  activation scratch arena      2 S  persistent state (KV, GDN, conv)      3 H  host-written inputs
// All offsets in push constants are in 32-bit words; kernels never assume a subgroup size.
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint C1 = 1;
layout(constant_id = 2) const uint C2 = 0;
layout(std430, binding = 0) readonly buffer Wu { uint w[]; };
layout(std430, binding = 0) readonly buffer Wf { float wf[]; };
layout(std430, binding = 1) buffer Af { float a[]; };
layout(std430, binding = 1) buffer A4 { vec4 a4[]; };
layout(std430, binding = 1) buffer Au { uint au[]; };
layout(std430, binding = 2) buffer Sf { float s[]; };
layout(std430, binding = 2) buffer S4 { vec4 s4[]; };
layout(std430, binding = 2) buffer Su { uint su[]; };
layout(std430, binding = 3) readonly buffer Hu { uint h[]; };
layout(std430, binding = 3) readonly buffer Hf { float hf[]; };
const uint NONE = 0xFFFFFFFFu;
float sigm(float x) { return 1.0 / (1.0 + exp(-x)); }
float silu(float x) { return x / (1.0 + exp(-x)); }
