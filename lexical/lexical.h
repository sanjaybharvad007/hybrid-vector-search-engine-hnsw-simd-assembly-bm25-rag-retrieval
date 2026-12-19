/* lexical: a BM25 inverted index, written in Rust, behind a C interface.
 * Text is UTF-8. Tokens are maximal runs of ASCII letters and digits, lower-cased; everything else separates. */
#ifndef LEXICAL_H
#define LEXICAL_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct lex_index lex_index;

lex_index *lex_create(double k1, double b);
void lex_free(lex_index *index);
/* Add one document; returns its id (0, 1, 2, ...), or -1 if text is not valid UTF-8. */
int lex_add(lex_index *index, const char *text, size_t len);
int lex_size(const lex_index *index);
/* Top k documents by BM25, best first; ties by smaller id. Returns how many were written (documents with score 0 are left out). */
int lex_search(const lex_index *index, const char *query, size_t len, int k, int *ids, double *scores);
/* Number of tokens in a text, by the same tokenizer the index uses; -1 if not valid UTF-8. */
int lex_count_tokens(const char *text, size_t len);

#ifdef __cplusplus
}
#endif
#endif
