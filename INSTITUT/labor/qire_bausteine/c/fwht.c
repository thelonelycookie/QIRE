/*
 * Schnelle Walsh-Hadamard-Transformation (FWHT), ganzzahlig und float32.
 *
 * Nur Addition/Subtraktion (Schmetterlinge), optional mit fusionierter
 * Vorzeichen-Diagonale vor der Transformation (y = H * (s .* x), s in {-1,+1}).
 * Unnormiert: H*H = n*I. Normierung (1/sqrt(n)) nur bei float32 ueber `skala`.
 *
 * Portabel (x86 und ARM): reines C99, keine Intrinsics; die Schleifen sind so
 * gebaut, dass gcc/clang sie mit -O3 selbst vektorisieren (SSE/AVX bzw. NEON).
 * OpenMP ist optional (nur wenn mit -fopenmp gebaut).
 *
 * Ganzzahl-Ueberlauf: int16/int32 laufen bei |x|*n >= 2^15 bzw. 2^31 modulo
 * 2^16 bzw. 2^32 ueber (kein Fehler, Aufrufer muss die Grenze einhalten).
 * Die Addition rechnet ueber uint32 und ist damit ohne undefiniertes Verhalten.
 *
 * Schnittstelle (alle: x liegt als [batch][n] zeilenweise zusammenhaengend,
 * Transformation je Zeile, an Ort und Stelle; n Zweierpotenz >= 1):
 *   fwht_i16 (int16_t *x, int64_t batch, int64_t n, const int8_t *vz, int threads)
 *   fwht_i32 (int32_t *x, int64_t batch, int64_t n, const int8_t *vz, int threads)
 *   fwht_f32 (float   *x, int64_t batch, int64_t n, const int8_t *vz, float skala, int threads)
 * vz = NULL: keine Diagonale. Rueckgabe 0 = ok, -1 = n keine Zweierpotenz.
 */
#include <stdint.h>
#include <stddef.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int ist_zweierpotenz(int64_t n) { return n >= 1 && (n & (n - 1)) == 0; }

/* Eine Zeile: Vorzeichen (optional), dann Radix-4-Anfang (h=1,2), dann Radix-2-Stufen.
 * Vorlage per Makro, damit int16/int32/float denselben Ablauf haben. */
#define FWHT_ZEILE(NAME, T, ADD, SUB, VZ_ANWENDEN)                              \
static void NAME(T *restrict x, int64_t n, const int8_t *restrict vz)           \
{                                                                               \
    if (vz) { for (int64_t j = 0; j < n; j++) { VZ_ANWENDEN } }                 \
    int64_t h = 1;                                                              \
    if (n >= 4) {                                                               \
        for (int64_t i = 0; i < n; i += 4) {                                    \
            T a = x[i], b = x[i + 1], c = x[i + 2], d = x[i + 3];               \
            T ab = ADD(a, b), amb = SUB(a, b), cd = ADD(c, d), cmd = SUB(c, d); \
            x[i] = ADD(ab, cd);  x[i + 1] = ADD(amb, cmd);                      \
            x[i + 2] = SUB(ab, cd); x[i + 3] = SUB(amb, cmd);                   \
        }                                                                       \
        h = 4;                                                                  \
    }                                                                           \
    for (; h < n; h <<= 1) {                                                    \
        for (int64_t i = 0; i < n; i += 2 * h) {                                \
            T *restrict p = x + i;                                              \
            T *restrict q = x + i + h;                                          \
            for (int64_t j = 0; j < h; j++) {                                   \
                T a = p[j], b = q[j];                                           \
                p[j] = ADD(a, b);                                               \
                q[j] = SUB(a, b);                                               \
            }                                                                   \
        }                                                                       \
    }                                                                           \
}

#define ADD_F(a, b) ((a) + (b))
#define SUB_F(a, b) ((a) - (b))
#define ADD_I16(a, b) ((int16_t)((uint32_t)(a) + (uint32_t)(b)))
#define SUB_I16(a, b) ((int16_t)((uint32_t)(a) - (uint32_t)(b)))
#define ADD_I32(a, b) ((int32_t)((uint32_t)(a) + (uint32_t)(b)))
#define SUB_I32(a, b) ((int32_t)((uint32_t)(a) - (uint32_t)(b)))

/* Vorzeichen ohne Multiplikation: Negieren, wo vz < 0 */
#define VZ_F   x[j] = (vz[j] < 0) ? -x[j] : x[j];
#define VZ_I16 x[j] = (vz[j] < 0) ? (int16_t)(0u - (uint32_t)x[j]) : x[j];
#define VZ_I32 x[j] = (vz[j] < 0) ? (int32_t)(0u - (uint32_t)x[j]) : x[j];

FWHT_ZEILE(zeile_f32, float, ADD_F, SUB_F, VZ_F)
FWHT_ZEILE(zeile_i16, int16_t, ADD_I16, SUB_I16, VZ_I16)
FWHT_ZEILE(zeile_i32, int32_t, ADD_I32, SUB_I32, VZ_I32)

#ifdef _OPENMP
#define OMP_ANZAHL(threads) if ((threads) > 1) omp_set_num_threads(threads);
#define OMP_FOR _Pragma("omp parallel for schedule(static) if (threads > 1)")
#else
#define OMP_ANZAHL(threads)
#define OMP_FOR
#endif

int fwht_i16(int16_t *x, int64_t batch, int64_t n, const int8_t *vz, int threads)
{
    if (!ist_zweierpotenz(n)) return -1;
    OMP_ANZAHL(threads)
    OMP_FOR
    for (int64_t b = 0; b < batch; b++) zeile_i16(x + b * n, n, vz);
    return 0;
}

int fwht_i32(int32_t *x, int64_t batch, int64_t n, const int8_t *vz, int threads)
{
    if (!ist_zweierpotenz(n)) return -1;
    OMP_ANZAHL(threads)
    OMP_FOR
    for (int64_t b = 0; b < batch; b++) zeile_i32(x + b * n, n, vz);
    return 0;
}

int fwht_f32(float *x, int64_t batch, int64_t n, const int8_t *vz, float skala, int threads)
{
    if (!ist_zweierpotenz(n)) return -1;
    OMP_ANZAHL(threads)
    OMP_FOR
    for (int64_t b = 0; b < batch; b++) {
        float *z = x + b * n;
        zeile_f32(z, n, vz);
        if (skala != 1.0f) for (int64_t j = 0; j < n; j++) z[j] *= skala;
    }
    return 0;
}

/* Version/Faehigkeiten fuer die Python-Anbindung: 1 = mit OpenMP gebaut */
int fwht_mit_openmp(void)
{
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}
