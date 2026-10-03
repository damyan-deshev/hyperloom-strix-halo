/* SPDX-FileCopyrightText: 2026 Hyperloom contributors
 * SPDX-License-Identifier: MIT
 */
/* A CPU-only plumbing fixture, not an inference implementation. */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *input = fopen(argv[1], "rb");
    if (!input) return 3;
    unsigned char buffer[65536];
    uint64_t sum = 0;
    size_t count;
    while ((count = fread(buffer, 1, sizeof(buffer), input)) != 0)
        for (size_t i = 0; i < count; ++i) sum += buffer[i];
    if (ferror(input)) { fclose(input); return 4; }
    fclose(input);
    printf("%" PRIu64 "\n", sum);
    return 0;
}
