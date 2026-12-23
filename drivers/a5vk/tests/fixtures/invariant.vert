#version 450
// Without the qualifier, the compiler changes the expression to a * (b + c),
// which can have a different result. Compile this file without -O: the SPIR-V
// optimizer makes the same change.
layout(location = 0) in vec4 a;
layout(location = 1) in vec4 b;
layout(location = 2) in vec4 c;
invariant gl_Position;
void main() { gl_Position = a * b + a * c; }
