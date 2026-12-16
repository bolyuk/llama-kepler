__global__ void kp_gate(volatile unsigned * c, unsigned v) { while (*c < v) { } }
extern "C" const void * kp_gate_fn() { return (const void *) kp_gate; }
