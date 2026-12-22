#version 450
// GPU clear, sint colour targets: the clear value arrives as a push constant,
// so one pipeline serves every clear value (drivers/a5vk/src/clear.rs).
layout(push_constant) uniform Clear { ivec4 value; } pc;
layout(location = 0) out ivec4 color;
void main() { color = pc.value; }
