package com.stvupt.qscanner

import android.content.Context
import android.util.Log
import org.json.JSONObject

class Tokenizer(context: Context, private val vocabAssetPath: String = DEFAULT_VOCAB_ASSET) :
    OnDeviceTokenizer {
    private val vocab: Map<String, Int>

    init {
        vocab = try {
            context.assets.open(vocabAssetPath).bufferedReader().useLines { lines ->
                lines.mapIndexed { idx, token -> token.trim() to idx }.toMap()
            }
        } catch (e: Exception) {
            // vocab.txt missing — try extracting the WordPiece vocab from tokenizer.json
            extractVocabFromTokenizerJson(context, vocabAssetPath) ?: run {
                Log.w(TAG, "No vocab found at $vocabAssetPath — char-level stub active")
                emptyMap()
            }
        }
    }

    private fun extractVocabFromTokenizerJson(
        context: Context,
        vocabPath: String
    ): Map<String, Int>? {
        val dir = vocabPath.substringBeforeLast('/')
        return try {
            val text = context.assets.open("$dir/tokenizer.json").bufferedReader().readText()
            val model = JSONObject(text).getJSONObject("model")
            if (model.optString("type") != "WordPiece") return null
            val vocabObj = model.getJSONObject("vocab")
            HashMap<String, Int>(vocabObj.length()).apply {
                vocabObj.keys().forEach { key -> this[key] = vocabObj.getInt(key) }
            }.also { Log.i(TAG, "Loaded ${it.size} vocab entries from $dir/tokenizer.json") }
        } catch (e: Exception) {
            null
        }
    }

    override fun tokenize(text: String, maxLen: Int): LongArray {
        val ids = mutableListOf(CLS_ID)
        if (vocab.isEmpty()) {
            text.take(maxLen - 2).forEach { ids.add(it.code.coerceIn(0, 30521)) }
        } else {
            for (word in basicTokenize(text)) {
                wordPiece(word).forEach { ids.add(it) }
                if (ids.size >= maxLen - 1) break
            }
        }
        ids.add(SEP_ID)
        return ids.take(maxLen).map { it.toLong() }.toLongArray()
    }

    private fun basicTokenize(text: String): List<String> {
        // Step 1: clean control chars, normalize whitespace, add spaces around CJK characters
        val cleaned = buildString {
            for (ch in text) {
                val cp = ch.code
                when {
                    cp == 0 || cp == 0xFFFD -> Unit  // drop null / replacement char
                    ch.isWhitespace() -> append(' ')  // before control: \t \n \r → space
                    ch.category == CharCategory.CONTROL -> Unit  // drop other control chars
                    isChineseChar(cp) -> append(' ').append(ch).append(' ')
                    else -> append(ch)
                }
            }
        }

        // Step 2: whitespace-tokenize, then per token: lowercase, strip accents, split on punct
        val tokens = mutableListOf<String>()
        for (raw in cleaned.trim().split(Regex("\\s+"))) {
            if (raw.isEmpty()) continue
            tokens.addAll(splitOnPunctuation(stripAccents(raw.lowercase())))
        }
        return tokens.filter { it.isNotEmpty() }
    }

    private fun stripAccents(text: String): String {
        val nfd = java.text.Normalizer.normalize(text, java.text.Normalizer.Form.NFD)
        return nfd.filter { it.category != CharCategory.NON_SPACING_MARK }
    }

    private fun splitOnPunctuation(text: String): List<String> {
        val result = mutableListOf<String>()
        val current = StringBuilder()
        for (ch in text) {
            if (isPunctuation(ch)) {
                if (current.isNotEmpty()) { result.add(current.toString()); current.clear() }
                result.add(ch.toString())
            } else {
                current.append(ch)
            }
        }
        if (current.isNotEmpty()) result.add(current.toString())
        return result
    }

    private fun isPunctuation(ch: Char): Boolean {
        val cp = ch.code
        // All non-letter/digit ASCII 33-126 is treated as punctuation (matches BERT reference)
        if (cp in 33..47 || cp in 58..64 || cp in 91..96 || cp in 123..126) return true
        return ch.category in PUNCT_CATEGORIES
    }

    private fun isChineseChar(cp: Int): Boolean =
        cp in 0x4E00..0x9FFF || cp in 0x3400..0x4DBF || cp in 0xF900..0xFAFF ||
        cp in 0x20000..0x2A6DF || cp in 0x2A700..0x2B73F ||
        cp in 0x2B740..0x2B81F || cp in 0x2B820..0x2CEAF || cp in 0x2F800..0x2FA1F

    private fun wordPiece(word: String): List<Int> {
        if (word.length > MAX_CHARS_PER_WORD) return listOf(UNK_ID)
        val tokens = mutableListOf<Int>()
        var start = 0
        while (start < word.length) {
            var end = word.length
            var found: Int? = null
            while (start < end) {
                val sub = if (start == 0) word.substring(start, end) else "##${word.substring(start, end)}"
                found = vocab[sub]
                if (found != null) break
                end--
            }
            if (found == null) return listOf(UNK_ID)
            tokens.add(found)
            start = end
        }
        return tokens
    }

    companion object {
        private const val TAG = "BertTokenizer"
        private const val UNK_ID = 100
        private const val CLS_ID = 101
        private const val SEP_ID = 102
        private const val MAX_CHARS_PER_WORD = 200
        private const val DEFAULT_VOCAB_ASSET = "distilbert/vocab.txt"

        // All Unicode "P" general category subtypes — used for punctuation splitting
        private val PUNCT_CATEGORIES = setOf(
            CharCategory.CONNECTOR_PUNCTUATION,
            CharCategory.DASH_PUNCTUATION,
            CharCategory.START_PUNCTUATION,
            CharCategory.END_PUNCTUATION,
            CharCategory.INITIAL_QUOTE_PUNCTUATION,
            CharCategory.FINAL_QUOTE_PUNCTUATION,
            CharCategory.OTHER_PUNCTUATION
        )
    }
}
