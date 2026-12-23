#version 450
// Operations that A5xx does not have: a projective lookup, and the size of a
// multisampled image.
layout(set = 0, binding = 0) uniform sampler2D image;
layout(set = 0, binding = 1) uniform sampler2DMS samples;
layout(location = 0) in vec3 position;
layout(location = 0) out vec4 result;
void main() { result = textureProj(image, position) * float(textureSize(samples).x); }
