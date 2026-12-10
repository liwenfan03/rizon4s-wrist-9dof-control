/* 统计堆分配次数，用来验证 update() 里没有 malloc / new（包括 MuJoCo、DAQP 这些 C 库里的）。
 *   macOS : libmalloc 的 malloc_logger 钩子（每次分配都会回调）
 *   glibc : 在可执行文件里覆盖 malloc 系列，转发给 __libc_*
 *   其他  : 不支持，armctrl_alloc_hook_install() 返回 0
 */
#include <stddef.h>
#include <stdint.h>

static volatile long g_count = 0;
static volatile int g_on = 0;

void armctrl_alloc_count_enable(int on) { g_on = on; }
long armctrl_alloc_count(void) { return g_count; }

#if defined(__APPLE__)

typedef void(malloc_logger_t)(uint32_t type, uintptr_t a1, uintptr_t a2, uintptr_t a3, uintptr_t result,
                              uint32_t skip);
extern malloc_logger_t* malloc_logger;

static void hook(uint32_t type, uintptr_t a1, uintptr_t a2, uintptr_t a3, uintptr_t result, uint32_t skip) {
  (void)a1; (void)a2; (void)a3; (void)result; (void)skip;
  if (g_on && (type & 2u)) g_count++;   /* MALLOC_LOG_TYPE_ALLOCATE */
}

int armctrl_alloc_hook_install(void) {
  malloc_logger = hook;
  return 1;
}

#elif defined(__GLIBC__)

extern void* __libc_malloc(size_t n);
extern void* __libc_calloc(size_t a, size_t n);
extern void* __libc_realloc(void* p, size_t n);
extern void* __libc_memalign(size_t a, size_t n);
extern void __libc_free(void* p);

void* malloc(size_t n) { if (g_on) g_count++; return __libc_malloc(n); }
void* calloc(size_t a, size_t n) { if (g_on) g_count++; return __libc_calloc(a, n); }
void* realloc(void* p, size_t n) { if (g_on) g_count++; return __libc_realloc(p, n); }
void free(void* p) { __libc_free(p); }
void* memalign(size_t a, size_t n) { if (g_on) g_count++; return __libc_memalign(a, n); }
void* aligned_alloc(size_t a, size_t n) { if (g_on) g_count++; return __libc_memalign(a, n); }
int posix_memalign(void** out, size_t a, size_t n) {
  void* p;
  if (g_on) g_count++;
  p = __libc_memalign(a, n);
  if (!p) return 12; /* ENOMEM */
  *out = p;
  return 0;
}

int armctrl_alloc_hook_install(void) { return 1; }

#else

int armctrl_alloc_hook_install(void) { return 0; }

#endif
