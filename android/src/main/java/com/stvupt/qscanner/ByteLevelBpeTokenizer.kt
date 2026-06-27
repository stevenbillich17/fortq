package com.stvupt.qscanner

import android.content.Context
import android.util.Log
import org.json.JSONObject


class ByteLevelBpeTokenizer(
    context: Context,
    tokenizerJsonAssetPath: String
) : OnDeviceTokenizer {

    private val vocab: Map<String, Int>
    private val merges: Map<Pair<String, String>, Int>
    private val splitRegex: Regex
    private val eosId: Int

    init {
        val text = context.assets.open(tokenizerJsonAssetPath).bufferedReader().readText()
        val root = JSONObject(text)
        val model = root.getJSONObject("model")

        // vocab: token_string → id
        val vocabObj = model.getJSONObject("vocab")
        val v = HashMap<String, Int>(vocabObj.length())
        vocabObj.keys().forEach { key -> v[key] = vocabObj.getInt(key) }
        vocab = v

        // merges: (left, right) → rank (position in merge list = lower rank wins)
        val mergesArr = model.getJSONArray("merges")
        val m = HashMap<Pair<String, String>, Int>(mergesArr.length())
        for (i in 0 until mergesArr.length()) {
            val pair = mergesArr.getJSONArray(i)
            m[Pair(pair.getString(0), pair.getString(1))] = i
        }
        merges = m

        // Pull the split regex exactly as written in tokenizer.json so we stay in sync
        // with the Python tokenizer. For Jina this is the GPT-4 / tiktoken regex.
        splitRegex = try {
            val pretokenizers = root.getJSONObject("pre_tokenizer").getJSONArray("pretokenizers")
            // The first pretokenizer in the Sequence is the Split with the regex pattern
            val regexStr = pretokenizers.getJSONObject(0)
                .getJSONObject("pattern")
                .getString("Regex")
            Regex(regexStr)
        } catch (e: Exception) {
            Log.w(TAG, "Could not extract split regex; falling back to whitespace split")
            Regex("""\S+""")
        }

        eosId = vocab["<|end_of_text|>"] ?: vocab.values.maxOrNull() ?: 0
        Log.i(TAG, "Loaded from $tokenizerJsonAssetPath: ${vocab.size} tokens, ${merges.size} merges")
    }

    override fun tokenize(text: String, maxLen: Int): LongArray {
        val ids = mutableListOf<Int>()
        for (word in splitRegex.findAll(text).map { it.value }) {
            if (ids.size >= maxLen - 1) break
            val byteTokens = encodeToByteTokens(word)
            for (token in bpeMerge(byteTokens)) {
                val id = vocab[token] ?: continue
                ids.add(id)
                if (ids.size >= maxLen - 1) break
            }
        }
        if (ids.size < maxLen) ids.add(eosId)
        return ids.take(maxLen).map { it.toLong() }.toLongArray()
    }

    private fun encodeToByteTokens(word: String): MutableList<String> =
        word.toByteArray(Charsets.UTF_8).mapTo(mutableListOf()) {
            BYTES_TO_UNICODE[it.toInt() and 0xFF]
        }

    private fun bpeMerge(tokens: MutableList<String>): List<String> {
        while (tokens.size > 1) {
            var bestRank = Int.MAX_VALUE
            var bestIdx = -1
            for (i in 0 until tokens.size - 1) {
                val rank = merges[Pair(tokens[i], tokens[i + 1])] ?: continue
                if (rank < bestRank) { bestRank = rank; bestIdx = i }
            }
            if (bestIdx == -1) break
            tokens[bestIdx] = tokens[bestIdx] + tokens[bestIdx + 1]
            tokens.removeAt(bestIdx + 1)
        }
        return tokens
    }

    companion object {
        private const val TAG = "ByteLevelBpeTokenizer"

        // GPT-2 bytes_to_unicode: maps each byte value (0-255) to a printable Unicode character.
        // Bytes 33-126, 161-172, 174-255 map to themselves.
        // The remaining 68 "invisible" bytes (0-32, 127-160, 173) map to U+0100..U+0143.
        // Space (byte 32) becomes Ġ (U+0120), which is the prefix seen in BPE merge rules.
        private val BYTES_TO_UNICODE: Array<String> = run {
            val bs = mutableListOf<Int>()
            for (b in 33..126) bs.add(b)
            for (b in 161..172) bs.add(b)
            for (b in 174..255) bs.add(b)
            val cs = bs.toMutableList()
            var n = 0
            for (b in 0..255) {
                if (b !in bs) { bs.add(b); cs.add(256 + n); n++ }
            }
            val table = arrayOfNulls<String>(256)
            bs.forEachIndexed { i, b -> table[b] = cs[i].toChar().toString() }
            @Suppress("UNCHECKED_CAST")
            table as Array<String>
        }
    }
}
