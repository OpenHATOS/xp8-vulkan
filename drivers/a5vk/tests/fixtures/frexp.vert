#version 450
layout(location=0) in float a; layout(location=0) flat out int e; layout(location=1) out float m;
void main(){ int x; m = frexp(a, x); e = x; gl_Position = vec4(a); }
