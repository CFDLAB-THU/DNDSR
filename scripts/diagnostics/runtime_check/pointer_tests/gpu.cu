__attribute__((global)) void Kernel(int *values) {}
__attribute__((device)) int *Device(int *values) { return values; }
__attribute__((host, device)) int *Dual(int *values) { return values; }
int *Host(int *values) { return values; }
__attribute__((constant)) int *deviceConstant;
__attribute__((device)) int *deviceGlobal;
