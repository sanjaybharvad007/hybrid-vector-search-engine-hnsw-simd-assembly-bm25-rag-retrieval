; Squared Euclidean distance between two float32 arrays, written by hand for AVX2 + FMA.
;
;   float vs_l2sq_asm(const float *a, const float *b, size_t n);
;   System V AMD64 calling convention: rdi = a, rsi = b, rdx = n, result in xmm0.
;
; Two accumulators (ymm0, ymm2) are used so that consecutive fused multiply-adds do not wait on each
; other: one FMA takes about 4 cycles but two can be in flight at once.

global vs_l2sq_asm
section .text

vs_l2sq_asm:
    vxorps  ymm0, ymm0, ymm0            ; accumulator 1
    vxorps  ymm2, ymm2, ymm2            ; accumulator 2
    mov     rcx, rdx
    shr     rcx, 4                      ; number of 16-float blocks
    jz      .eight
.loop16:
    vmovups ymm1, [rdi]
    vmovups ymm3, [rdi + 32]
    vsubps  ymm1, ymm1, [rsi]
    vsubps  ymm3, ymm3, [rsi + 32]
    vfmadd231ps ymm0, ymm1, ymm1        ; acc1 += d * d
    vfmadd231ps ymm2, ymm3, ymm3        ; acc2 += d * d
    add     rdi, 64
    add     rsi, 64
    dec     rcx
    jnz     .loop16
.eight:
    test    rdx, 8                      ; one more block of 8?
    jz      .reduce
    vmovups ymm1, [rdi]
    vsubps  ymm1, ymm1, [rsi]
    vfmadd231ps ymm0, ymm1, ymm1
    add     rdi, 32
    add     rsi, 32
.reduce:
    vaddps  ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1          ; add the high half to the low half
    vaddps  xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0            ; xmm0[0] = sum of the 8 lanes
    and     rdx, 7                      ; the last 0..7 floats, one at a time
    jz      .done
.tail:
    vmovss  xmm1, [rdi]
    vsubss  xmm1, xmm1, [rsi]
    vfmadd231ss xmm0, xmm1, xmm1
    add     rdi, 4
    add     rsi, 4
    dec     rdx
    jnz     .tail
.done:
    vzeroupper
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
