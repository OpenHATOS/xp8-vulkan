/* SPDX-License-Identifier: MIT */
#include "a5vk_compiler.h"

#include <stdio.h>
#include <stdlib.h>

/* Read the existing const.comp.spv fixture and test the target compiler ABI
 * without needing a GPU or a cross-compiled Rust test harness. */
int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s CONST_COMP_SPV\n", argv[0]);
        return 2;
    }
    FILE *file = fopen(argv[1], "rb");
    if (!file) {
        perror(argv[1]);
        return 1;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        perror("fseek");
        fclose(file);
        return 1;
    }
    long size = ftell(file);
    if (size <= 0 || size % 4 != 0) {
        fprintf(stderr, "invalid SPIR-V fixture size\n");
        fclose(file);
        return 1;
    }
    rewind(file);
    uint8_t *spirv = malloc((size_t)size);
    if (!spirv || fread(spirv, 1, (size_t)size, file) != (size_t)size) {
        fprintf(stderr, "could not read SPIR-V fixture\n");
        free(spirv);
        fclose(file);
        return 1;
    }
    fclose(file);

    struct a5vk_binding_map binding = { .kind = A5VK_BINDING_SSBO };
    struct a5vk_compile_request request = {
        .abi_version = A5VK_COMPILER_ABI_VERSION,
        .spirv = spirv,
        .spirv_size = (size_t)size,
        .stage = A5VK_STAGE_COMPUTE,
        .bindings = &binding,
        .binding_count = 1,
        .entry_point = "main",
    };
    struct a5vk_compiled_shader result = {0};
    printf("%s\n", a5vk_compiler_version());
    int rc = a5vk_compile_spirv(&request, &result);
    printf("compile=%d ABI=%u dwords=%u workgroup=%u,%u,%u ssbos=%u\n",
           rc, result.abi_version, result.code_dwords,
           result.workgroup_size[0], result.workgroup_size[1],
           result.workgroup_size[2], result.num_ssbos);
    int passed = rc == 0 && result.abi_version == A5VK_COMPILER_ABI_VERSION &&
                 result.code && result.code_dwords > 0 && result.num_ssbos == 1 &&
                 result.workgroup_size[0] == 1 && result.workgroup_size[1] == 1 &&
                 result.workgroup_size[2] == 1;
    a5vk_free_compiled_shader(&result);
    free(spirv);
    return passed ? 0 : 1;
}
