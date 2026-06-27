package com.stvupt.qscanner

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.util.Log
import java.io.File
import java.util.Locale

object DeviceProfile {
    private const val TAG = "DeviceProfile"

    fun dump(context: Context) {
        val actManager = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        actManager.getMemoryInfo(memInfo)
        val totalRamMb = memInfo.totalMem / (1024L * 1024L)
        val processorCount = Runtime.getRuntime().availableProcessors()
        val cpuAbi = Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown"

        val outDir = File(context.filesDir, "benchmarks_mem").apply { mkdirs() }
        val file = File(outDir, "device_profile.json")
        file.bufferedWriter().use { w ->
            w.appendLine("{")
            w.appendLine("  \"manufacturer\": \"${Build.MANUFACTURER}\",")
            w.appendLine("  \"model\": \"${Build.MODEL}\",")
            w.appendLine("  \"sdk\": ${Build.VERSION.SDK_INT},")
            w.appendLine("  \"android_release\": \"${Build.VERSION.RELEASE}\",")
            w.appendLine("  \"cpu_abi\": \"$cpuAbi\",")
            w.appendLine("  \"total_ram_mb\": $totalRamMb,")
            w.appendLine("  \"processor_count\": $processorCount")
            w.appendLine("}")
        }
        Log.i(TAG, "Device profile written to ${file.absolutePath}")
    }
}
