#version 430
layout(early_fragment_tests) in;
layout(location = 0) out vec4 color_out;
layout(depth_less) out float gl_FragDepth;
void main() { color_out = vec4(1,0,0,1); gl_FragDepth = 0.7; }
