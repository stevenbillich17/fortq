package com.stvupt.qscanner

import android.accessibilityservice.AccessibilityServiceInfo
import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.provider.Settings
import android.view.accessibility.AccessibilityManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import androidx.lifecycle.lifecycleScope
import com.stvupt.qscanner.ui.theme.QScannerTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    private val serviceEnabled = mutableStateOf(false)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            QScannerTheme {
                MainScreen(
                    serviceEnabled = serviceEnabled.value,
                    onOpenSettings = { startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) },
                    onRunTest = { onStatus ->
                        onStatus("Running…")
                        lifecycleScope.launch {
                            withContext(Dispatchers.IO) {
                                MessagePipeline(applicationContext).process("Test message from UI button")
                            }
                            onStatus("Complete — check Logcat")
                        }
                    },
                    onRunBenchmark = { onStatus ->
                        onStatus("Benchmark running…")
                        lifecycleScope.launch {
                            val summary = withContext(Dispatchers.IO) {
                                TokenizerBenchmark(applicationContext).run()
                            }
                            if (summary.messageCount == 0) {
                                onStatus("No messages found in sample_data.txt")
                            } else {
                                onStatus(
                                    "Done. Mean: ${"%.3f".format(summary.crossRunMeanMs)} ms " +
                                        "(CV: ${"%.1f".format(summary.crossRunCvPct)}%). " +
                                        "CSV: ${summary.csvPath}"
                                )
                            }
                        }
                    },
                    onRunAllBenchmarks = { onStatus ->
                        onStatus("All-model benchmarks running (5 runs × K-Fold)…")
                        lifecycleScope.launch {
                            val result = withContext(Dispatchers.IO) {
                                AllModelBenchmarkRunner(applicationContext).run()
                            }
                            val totalModels = result.embeddingSummaries.size
                            if (totalModels == 0) {
                                onStatus("No models configured")
                            } else if (result.embeddingSummaries.all { it.messageCount == 0 }) {
                                onStatus("No messages found in sample_data.txt")
                            } else {
                                val best = result.embeddingSummaries
                                    .filter { it.messageCount > 0 }
                                    .minByOrNull { it.crossRunMeanMs }
                                onStatus(
                                    "Done. Models: $totalModels. " +
                                        "Fastest: ${best?.modelName} (${"%.1f".format(best?.crossRunMeanMs)} ms). " +
                                        "Output: ${result.embeddingOutputDir}"
                                )
                            }
                        }
                    }
                )
            }
        }
    }

    override fun onResume() {
        super.onResume()
        serviceEnabled.value = checkAccessibilityEnabled()
    }

    private fun checkAccessibilityEnabled(): Boolean {
        val manager = getSystemService(Context.ACCESSIBILITY_SERVICE) as AccessibilityManager
        return manager.getEnabledAccessibilityServiceList(AccessibilityServiceInfo.FEEDBACK_ALL_MASK)
            .any { it.resolveInfo.serviceInfo.packageName == packageName }
    }
}

@Composable
private fun MainScreen(
    serviceEnabled: Boolean,
    onOpenSettings: () -> Unit,
    onRunTest: (onStatus: (String) -> Unit) -> Unit,
    onRunBenchmark: (onStatus: (String) -> Unit) -> Unit,
    onRunAllBenchmarks: (onStatus: (String) -> Unit) -> Unit
) {
    var testStatus by remember { mutableStateOf("") }

    Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .padding(24.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text("QScanner", style = MaterialTheme.typography.headlineMedium)

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(12.dp)
                        .background(
                            color = if (serviceEnabled) Color(0xFF4CAF50) else Color(0xFFF44336),
                            shape = CircleShape
                        )
                )
                Text(
                    text = if (serviceEnabled) "Service enabled" else "Service disabled",
                    style = MaterialTheme.typography.bodyMedium
                )
            }

            if (!serviceEnabled) {
                OutlinedButton(onClick = onOpenSettings) {
                    Text("Open Accessibility Settings")
                }
            }

            Button(onClick = { onRunTest { testStatus = it } }) {
                Text("Test Pipeline")
            }

            Button(onClick = { onRunBenchmark { testStatus = it } }) {
                Text("Run Tokenizer Benchmark")
            }

            Button(onClick = { onRunAllBenchmarks { testStatus = it } }) {
                Text("Run All Model Benchmarks")
            }

            if (testStatus.isNotEmpty()) {
                Text(testStatus, style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}
