package com.hsclover.signtranslator

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognizerIntent
import android.speech.tts.TextToSpeech
import android.util.Size
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity() {
    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val httpClient = OkHttpClient.Builder()
        .pingInterval(20, TimeUnit.SECONDS)
        .build()
    private val waitingForResponse = AtomicBoolean(false)
    private val mainHandler = Handler(Looper.getMainLooper())
    private var webSocket: WebSocket? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private var lastSpokenSentence = ""
    private var currentSessionId = ""
    private var activePreset = "all"
    private var lastCandidates: List<Pair<String, Double>> = emptyList()
    private var voiceTargetInput: EditText? = null
    private var playbackTimer: Runnable? = null

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: KeypointOverlay
    private lateinit var serverInput: EditText
    private lateinit var portInput: EditText
    private lateinit var connectButton: Button
    private lateinit var statusView: TextView
    private lateinit var wordsView: TextView
    private lateinit var nmmTagsView: TextView
    private lateinit var candidatesRow: LinearLayout
    private lateinit var presetRow: LinearLayout
    private lateinit var sentenceView: TextView

    private val cameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera() else setStatus("카메라 권한이 필요합니다")
    }

    private val voiceInputLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode == RESULT_OK) {
            val spoken = result.data
                ?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)
                ?.firstOrNull()
                .orEmpty()
            if (spoken.isNotBlank()) {
                voiceTargetInput?.setText(spoken)
            }
        }
    }

    private fun parseHandLandmarks(points: org.json.JSONArray?): List<FloatArray> {
        if (points == null) return emptyList()
        return (0 until points.length()).mapNotNull { index ->
            val point = points.optJSONArray(index) ?: return@mapNotNull null
            if (point.length() < 2) null else floatArrayOf(
                point.optDouble(0).toFloat(),
                point.optDouble(1).toFloat(),
                1f
            )
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.statusBarColor = Color.rgb(15, 23, 42)
        window.navigationBarColor = Color.rgb(15, 23, 42)
        createLayout()
        tts = TextToSpeech(this) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val res = tts?.setLanguage(Locale.KOREAN)
                ttsReady = res != TextToSpeech.LANG_MISSING_DATA &&
                    res != TextToSpeech.LANG_NOT_SUPPORTED
            }
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun createLayout() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(12), dp(16), dp(12))
            setBackgroundColor(Color.rgb(15, 23, 42))
        }
        setContentView(root)

        val headerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        statusView = TextView(this).apply {
            text = "연결 대기 중"
            setTextColor(Color.WHITE)
            textSize = 14f
            setPadding(0, dp(4), dp(8), dp(8))
        }
        headerRow.addView(
            statusView,
            LinearLayout.LayoutParams(0, dp(48), 1f)
        )
        val settingsButton = ImageButton(this).apply {
            setImageResource(android.R.drawable.ic_menu_preferences)
            imageTintList = ColorStateList.valueOf(Color.WHITE)
            contentDescription = "설정"
            setBackgroundColor(Color.TRANSPARENT)
            setOnClickListener { showSettingsDialog() }
        }
        headerRow.addView(
            settingsButton,
            LinearLayout.LayoutParams(dp(48), dp(48))
        )
        root.addView(headerRow)

        val cameraContainer = FrameLayout(this).apply {
            setBackgroundColor(Color.BLACK)
        }
        previewView = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
        cameraContainer.addView(
            previewView,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            )
        )
        overlayView = KeypointOverlay(this).apply {
            visibility = if (
                getSharedPreferences(PREFERENCES, MODE_PRIVATE)
                    .getBoolean(KEYPOINT_VIEW_KEY, true)
            ) View.VISIBLE else View.GONE
        }
        cameraContainer.addView(
            overlayView,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            )
        )
        root.addView(
            cameraContainer,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
        )

        val results = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(10), dp(16), dp(10))
            setBackgroundColor(Color.rgb(30, 41, 59))
        }
        val presetScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
        }
        presetRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
        }
        presetScroll.addView(presetRow)
        results.addView(presetScroll)
        renderPresetChips()

        val glossHeader = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        glossHeader.addView(label("인식된 수어 단어 (GLOSSES)"))
        nmmTagsView = TextView(this).apply {
            text = ""
            textSize = 11f
            setTextColor(Color.rgb(216, 180, 254))
            setPadding(dp(8), dp(8), 0, dp(2))
        }
        glossHeader.addView(nmmTagsView)
        results.addView(glossHeader)

        wordsView = TextView(this).apply {
            text = "대기 중..."
            textSize = 18f
            setTextColor(Color.rgb(56, 189, 248))
        }
        results.addView(wordsView)

        candidatesRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, dp(6), 0, dp(2))
        }
        results.addView(candidatesRow)

        results.addView(label("번역된 문장 (REFINED SENTENCE)"))
        sentenceView = TextView(this).apply {
            text = "PC 서버 연결 후 수어 동작을 시작하세요."
            textSize = 18f
            setTextColor(Color.rgb(74, 222, 128))
        }
        results.addView(sentenceView)

        val actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, dp(8), 0, 0)
        }
        val speakButton = Button(this).apply {
            text = "읽기"
            textSize = 12f
            setOnClickListener { speakSentence(sentenceView.text.toString(), force = true) }
        }
        val signReplyButton = Button(this).apply {
            text = "음성·글→수어"
            textSize = 12f
            setOnClickListener { showTextToSignDialog() }
        }
        val feedbackButton = Button(this).apply {
            text = "수정 제보"
            textSize = 12f
            setOnClickListener { showFeedbackDialog() }
        }
        actionRow.addView(speakButton, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        actionRow.addView(signReplyButton, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.3f))
        actionRow.addView(feedbackButton, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        results.addView(actionRow)

        val resultsParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        )
        resultsParams.topMargin = dp(10)
        root.addView(results, resultsParams)
    }

    private fun showSettingsDialog() {
        val preferences = getSharedPreferences(PREFERENCES, MODE_PRIVATE)
        serverInput = EditText(this).apply {
            hint = "PC 서버 IP 또는 호스트명"
            setSingleLine(true)
            isEnabled = webSocket == null
            inputType = android.text.InputType.TYPE_CLASS_TEXT or
                android.text.InputType.TYPE_TEXT_VARIATION_URI
            setText(preferences.getString(SERVER_IP_KEY, DEFAULT_SERVER_IP))
        }
        portInput = EditText(this).apply {
            hint = "포트"
            setSingleLine(true)
            isEnabled = webSocket == null
            inputType = android.text.InputType.TYPE_CLASS_NUMBER
            setText(preferences.getString(SERVER_PORT_KEY, DEFAULT_SERVER_PORT))
        }
        connectButton = Button(this).apply {
            text = if (webSocket == null) "서버 연결" else "연결 해제"
        }
        val keypointViewCheckBox = CheckBox(this).apply {
            text = "관절 보기"
            isChecked = preferences.getBoolean(KEYPOINT_VIEW_KEY, true)
            setOnCheckedChangeListener { _, checked ->
                preferences.edit().putBoolean(KEYPOINT_VIEW_KEY, checked).apply()
                overlayView.visibility = if (checked) View.VISIBLE else View.GONE
            }
        }
        val autoTtsCheckBox = CheckBox(this).apply {
            text = "문장 자동 음성 읽기 (TTS)"
            isChecked = preferences.getBoolean(AUTO_TTS_KEY, false)
            setOnCheckedChangeListener { _, checked ->
                preferences.edit().putBoolean(AUTO_TTS_KEY, checked).apply()
            }
        }

        val dialogContent = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(24), dp(8), dp(24), dp(8))
            addView(keypointViewCheckBox)
            addView(autoTtsCheckBox)
            addView(label("카메라 미리보기 위에 몸과 손가락 관절을 표시합니다."))
            addView(label("서버 IP"))
            addView(serverInput)
            addView(label("포트"))
            addView(portInput)
            addView(connectButton)
        }
        val dialog = AlertDialog.Builder(this)
            .setTitle("서버 설정")
            .setView(dialogContent)
            .setNegativeButton("닫기", null)
            .create()
        dialog.setOnShowListener {
            connectButton.setOnClickListener {
                if (webSocket == null) connectToServer() else disconnectFromServer()
                connectButton.text =
                    if (webSocket == null) "서버 연결" else "연결 해제"
            }
        }
        dialog.show()
    }

    private fun label(text: String) = TextView(this).apply {
        this.text = text
        textSize = 12f
        setTextColor(Color.LTGRAY)
        setPadding(0, dp(8), 0, dp(2))
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            cameraProvider = provider
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(Size(640, 480))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(cameraExecutor) { image ->
                analyzeFrame(image)
            }
            try {
                provider.unbindAll()
                provider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_FRONT_CAMERA,
                    preview,
                    analysis
                )
            } catch (error: Exception) {
                setStatus("카메라를 시작할 수 없습니다: ${error.localizedMessage}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun connectToServer() {
        val host = serverInput.text.toString().trim()
        val port = portInput.text.toString().trim().toIntOrNull()
        if (host.isBlank() || host.contains("/") || host.contains(":")) {
            setStatus("서버 IP 또는 호스트명을 확인하세요")
            return
        }
        if (port == null || port !in 1..65535) {
            setStatus("포트는 1~65535 사이의 숫자를 입력하세요")
            return
        }
        val request = try {
            Request.Builder().url("ws://$host:$port/ws?preset=$activePreset").build()
        } catch (error: IllegalArgumentException) {
            setStatus("서버 주소를 확인하세요: ${error.localizedMessage}")
            return
        }
        serverInput.isEnabled = false
        portInput.isEnabled = false
        getSharedPreferences(PREFERENCES, MODE_PRIVATE).edit()
            .putString(SERVER_IP_KEY, host)
            .putString(SERVER_PORT_KEY, port.toString())
            .apply()
        setStatus("연결 시도 중 ($host:$port)...")
        webSocket = httpClient.newWebSocket(request, object : WebSocketListener() {
            override fun onOpen(socket: WebSocket, response: Response) {
                runOnUiThread {
                    connectButton.text = "연결 해제"
                    setStatus("PC 서버 연결됨 (실시간 분석 중)")
                }
            }

            override fun onMessage(socket: WebSocket, text: String) {
                waitingForResponse.set(false)
                try {
                    val json = JSONObject(text)
                    val points = json.optJSONArray("keypoints")
                    val parsedPoints = if (points == null) emptyList() else {
                        (0 until points.length()).mapNotNull { index ->
                            val point = points.optJSONArray(index) ?: return@mapNotNull null
                            if (point.length() < 3) null else floatArrayOf(
                                point.optDouble(0).toFloat(),
                                point.optDouble(1).toFloat(),
                                point.optDouble(2).toFloat()
                            )
                        }
                    }
                    val hands = json.optJSONObject("hands")
                    val parsedHands = listOf(
                        parseHandLandmarks(hands?.optJSONArray("left")),
                        parseHandLandmarks(hands?.optJSONArray("right"))
                    )
                    val sessionId = json.optString("session_id")
                    if (sessionId.isNotBlank()) currentSessionId = sessionId
                    val preset = json.optString("preset")
                    if (preset.isNotBlank() && preset != activePreset) {
                        activePreset = preset
                    }
                    val candsJson = json.optJSONArray("candidates")
                    val parsedCandidates = if (candsJson == null) emptyList() else {
                        (0 until candsJson.length()).mapNotNull { i ->
                            val c = candsJson.optJSONObject(i) ?: return@mapNotNull null
                            val w = c.optString("word")
                            if (w.isBlank()) null else w to c.optDouble("prob", 0.0)
                        }
                    }
                    val tagsJson = json.optJSONArray("non_manual_tags")
                    val parsedTags = if (tagsJson == null) emptyList() else {
                        (0 until tagsJson.length()).mapNotNull { i ->
                            tagsJson.optString(i).takeIf { it.isNotBlank() }
                        }
                    }
                    runOnUiThread {
                        overlayView.setKeypoints(parsedPoints)
                        overlayView.setHands(parsedHands)
                        wordsView.text = json.optString("words").ifBlank { "대기 중..." }
                        nmmTagsView.text = if (parsedTags.isEmpty()) "" else parsedTags.joinToString(" ") { "[$it]" }
                        val newSentence = json.optString("sentence")
                            .ifBlank { "수어 동작을 시작하면 문장이 생성됩니다." }
                        sentenceView.text = newSentence
                        if (parsedCandidates.isNotEmpty()) {
                            lastCandidates = parsedCandidates
                            renderCandidateChips(parsedCandidates)
                        }
                        if (newSentence != lastSpokenSentence &&
                            !newSentence.startsWith("수어 동작") &&
                            !newSentence.startsWith("PC 서버")
                        ) {
                            lastSpokenSentence = newSentence
                            if (getSharedPreferences(PREFERENCES, MODE_PRIVATE)
                                    .getBoolean(AUTO_TTS_KEY, false)
                            ) {
                                speakSentence(newSentence, force = false)
                            }
                        }
                    }
                } catch (error: Exception) {
                    runOnUiThread { setStatus("서버 응답을 읽을 수 없습니다") }
                }
            }

            override fun onFailure(socket: WebSocket, error: Throwable, response: Response?) {
                waitingForResponse.set(false)
                webSocket = null
                runOnUiThread {
                    serverInput.isEnabled = true
                    portInput.isEnabled = true
                    connectButton.text = "서버 연결"
                    setStatus("연결 실패: ${error.localizedMessage ?: "서버 오류"}")
                }
            }

            override fun onClosed(socket: WebSocket, code: Int, reason: String) {
                waitingForResponse.set(false)
                webSocket = null
                runOnUiThread {
                    serverInput.isEnabled = true
                    portInput.isEnabled = true
                    connectButton.text = "서버 연결"
                    setStatus("서버 연결 닫힘")
                }
            }
        })
    }

    private fun disconnectFromServer() {
        webSocket?.close(1000, "User disconnected")
        webSocket = null
        waitingForResponse.set(false)
        if (::serverInput.isInitialized) serverInput.isEnabled = true
        if (::portInput.isInitialized) portInput.isEnabled = true
        if (::connectButton.isInitialized) connectButton.text = "서버 연결"
        overlayView.setKeypoints(emptyList())
        overlayView.setHands(emptyList())
        setStatus("연결 끊김")
    }

    private fun analyzeFrame(image: ImageProxy) {
        try {
            val socket = webSocket
            if (socket == null || !waitingForResponse.compareAndSet(false, true)) return

            val bitmap = image.toBitmap()
            val transformed = transformFrame(bitmap, image.imageInfo.rotationDegrees)
            val scaled = Bitmap.createScaledBitmap(transformed, 480, 640, true)
            val output = ByteArrayOutputStream()
            scaled.compress(Bitmap.CompressFormat.JPEG, 65, output)
            val sent = socket.send(ByteString.of(*output.toByteArray()))
            if (!sent) waitingForResponse.set(false)

            if (scaled !== transformed) scaled.recycle()
            if (transformed !== bitmap) transformed.recycle()
            bitmap.recycle()
        } catch (error: Exception) {
            waitingForResponse.set(false)
            setStatus("카메라 프레임 처리 오류: ${error.localizedMessage ?: "알 수 없는 오류"}")
        } finally {
            image.close()
        }
    }

    private fun transformFrame(bitmap: Bitmap, rotation: Int): Bitmap {
        val matrix = Matrix().apply {
            postRotate(rotation.toFloat())
            postScale(-1f, 1f)
        }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    private fun ImageProxy.toBitmap(): Bitmap {
        val plane = planes[0]
        val buffer = plane.buffer
        buffer.rewind()
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val row = ByteArray(rowStride)
        val packed = ByteArray(width * height * 4)
        val rowBytes = width * pixelStride
        var target = 0
        for (y in 0 until height) {
            buffer.position(y * rowStride)
            buffer.get(row, 0, rowBytes)
            var xOffset = 0
            for (x in 0 until width) {
                packed[target++] = row[xOffset]
                packed[target++] = row[xOffset + 1]
                packed[target++] = row[xOffset + 2]
                packed[target++] = row[xOffset + 3]
                xOffset += pixelStride
            }
        }
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
            it.copyPixelsFromBuffer(ByteBuffer.wrap(packed))
        }
    }

    private fun setStatus(text: String) {
        runOnUiThread { statusView.text = text }
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density).toInt()

    private fun serverBaseUrl(): String {
        val prefs = getSharedPreferences(PREFERENCES, MODE_PRIVATE)
        val host = prefs.getString(SERVER_IP_KEY, DEFAULT_SERVER_IP).orEmpty().trim()
        val port = prefs.getString(SERVER_PORT_KEY, DEFAULT_SERVER_PORT).orEmpty().trim()
        return "http://$host:$port"
    }

    private fun renderPresetChips() {
        val presets = listOf(
            "all" to "전체",
            "transit" to "교통",
            "emergency" to "긴급",
            "medical" to "병원",
            "payment" to "결제"
        )
        presetRow.removeAllViews()
        for ((id, label) in presets) {
            val btn = Button(this).apply {
                text = label
                textSize = 11f
                isAllCaps = false
                setBackgroundColor(if (id == activePreset) Color.rgb(2, 132, 199) else Color.rgb(51, 65, 85))
                setTextColor(Color.WHITE)
                setOnClickListener {
                    activePreset = id
                    renderPresetChips()
                    val msg = JSONObject().put("type", "set_preset").put("preset", id).toString()
                    webSocket?.send(msg)
                }
            }
            val lp = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                dp(34)
            ).apply { rightMargin = dp(6) }
            presetRow.addView(btn, lp)
        }
    }

    private fun renderCandidateChips(candidates: List<Pair<String, Double>>) {
        candidatesRow.removeAllViews()
        candidates.take(3).forEach { (word, prob) ->
            val pct = (prob * 100).toInt()
            val chip = Button(this).apply {
                text = "$word $pct%"
                textSize = 11f
                isAllCaps = false
                setBackgroundColor(Color.rgb(30, 58, 95))
                setTextColor(Color.rgb(186, 230, 253))
                setOnClickListener {
                    val msg = JSONObject().put("type", "select_word").put("word", word).toString()
                    webSocket?.send(msg)
                }
            }
            val lp = LinearLayout.LayoutParams(
                0,
                dp(36),
                1f
            ).apply { rightMargin = dp(4) }
            candidatesRow.addView(chip, lp)
        }
    }

    private fun speakSentence(text: String, force: Boolean) {
        if (!ttsReady || text.isBlank()) return
        if (!force && (text.startsWith("대기") || text.startsWith("PC 서버"))) return
        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "sign_tts")
    }

    private fun showTextToSignDialog() {
        val input = EditText(this).apply {
            hint = "상대방 말 입력 (예: 버스 어디 가요)"
        }
        voiceTargetInput = input
        val signView = SignPlaybackView(this)
        val infoView = TextView(this).apply {
            textSize = 12f
            setTextColor(Color.LTGRAY)
            setPadding(0, dp(6), 0, dp(6))
        }
        val btnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
        }
        val micBtn = Button(this).apply {
            text = "음성 입력"
            setOnClickListener {
                try {
                    val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                        putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                        putExtra(RecognizerIntent.EXTRA_LANGUAGE, "ko-KR")
                    }
                    voiceInputLauncher.launch(intent)
                } catch (_: Exception) {
                    infoView.text = "음성 인식을 사용할 수 없는 기기입니다."
                }
            }
        }
        val playBtn = Button(this).apply {
            text = "수어 재생"
            setOnClickListener {
                val query = input.text.toString().trim()
                if (query.isBlank()) return@setOnClickListener
                infoView.text = "수어 동작 불러오는 중..."
                cameraExecutor.execute {
                    try {
                        val body = JSONObject().put("text", query).toString()
                            .toRequestBody("application/json".toMediaType())
                        val req = Request.Builder()
                            .url("${serverBaseUrl()}/api/text-to-sign")
                            .post(body)
                            .build()
                        httpClient.newCall(req).execute().use { resp ->
                            val json = JSONObject(resp.body?.string().orEmpty())
                            val err = json.optString("error")
                            val frames = json.optJSONArray("frames") ?: JSONArray()
                            val fps = json.optInt("fps", 15).coerceAtLeast(1)
                            val matched = json.optJSONArray("matched_words")?.toString().orEmpty()
                            runOnUiThread {
                                if (err.isNotBlank()) {
                                    infoView.text = err
                                } else {
                                    infoView.text = "매칭: $matched (${frames.length()} 프레임)"
                                    startSignPlayback(signView, frames, fps)
                                }
                            }
                        }
                    } catch (e: Exception) {
                        runOnUiThread { infoView.text = "요청 실패: ${e.localizedMessage ?: "서버 오류"}" }
                    }
                }
            }
        }
        btnRow.addView(micBtn, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        btnRow.addView(playBtn, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))

        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(8))
            addView(input)
            addView(btnRow)
            addView(infoView)
            addView(signView, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(240)))
        }
        AlertDialog.Builder(this)
            .setTitle("음성·텍스트 → 수어 스켈레톤")
            .setView(container)
            .setOnDismissListener {
                playbackTimer?.let { mainHandler.removeCallbacks(it) }
                playbackTimer = null
                voiceTargetInput = null
            }
            .setNegativeButton("닫기", null)
            .show()
    }

    private fun startSignPlayback(view: SignPlaybackView, frames: JSONArray, fps: Int) {
        playbackTimer?.let { mainHandler.removeCallbacks(it) }
        if (frames.length() == 0) return
        val delayMs = (1000L / fps).coerceAtLeast(30L)
        var idx = 0
        val runnable = object : Runnable {
            override fun run() {
                if (idx >= frames.length()) return
                val frame = frames.optJSONObject(idx++)
                if (frame != null) view.setFrame(frame)
                mainHandler.postDelayed(this, delayMs)
            }
        }
        playbackTimer = runnable
        mainHandler.post(runnable)
    }

    private fun showFeedbackDialog() {
        val predicted = lastCandidates.firstOrNull()?.first.orEmpty()
        val input = EditText(this).apply {
            hint = "올바른 수어 단어 입력"
            setText(predicted)
        }
        AlertDialog.Builder(this)
            .setTitle("오인식 수정 제보")
            .setMessage(if (predicted.isNotBlank()) "현재 1위 예측: $predicted" else "올바른 단어를 입력해 주세요.")
            .setView(input)
            .setPositiveButton("저장") { _, _ ->
                val corrected = input.text.toString().trim()
                if (corrected.isBlank()) return@setPositiveButton
                cameraExecutor.execute {
                    try {
                        val candsArr = JSONArray().apply {
                            lastCandidates.forEach { (w, p) ->
                                put(JSONObject().put("word", w).put("prob", p))
                            }
                        }
                        val payload = JSONObject()
                            .put("session_id", currentSessionId)
                            .put("predicted", predicted)
                            .put("corrected", corrected)
                            .put("preset", activePreset)
                            .put("candidates", candsArr)
                            .toString()
                        val req = Request.Builder()
                            .url("${serverBaseUrl()}/api/feedback")
                            .post(payload.toRequestBody("application/json".toMediaType()))
                            .build()
                        httpClient.newCall(req).execute().use { resp ->
                            runOnUiThread {
                                setStatus(if (resp.isSuccessful) "피드백 저장 완료: $corrected" else "피드백 저장 실패")
                            }
                        }
                    } catch (_: Exception) {
                        runOnUiThread { setStatus("피드백 전송 실패") }
                    }
                }
            }
            .setNegativeButton("취소", null)
            .show()
    }

    override fun onDestroy() {
        playbackTimer?.let { mainHandler.removeCallbacks(it) }
        tts?.stop()
        tts?.shutdown()
        cameraProvider?.unbindAll()
        disconnectFromServer()
        cameraExecutor.shutdown()
        httpClient.dispatcher.executorService.shutdown()
        super.onDestroy()
    }

    private class SignPlaybackView(context: android.content.Context) : View(context) {
        private val edges = arrayOf(
            5 to 6, 5 to 7, 7 to 9, 6 to 8, 8 to 10, 5 to 11, 6 to 12, 11 to 12
        )
        private val handEdges = arrayOf(
            0 to 1, 1 to 2, 2 to 3, 3 to 4, 0 to 5, 5 to 6, 6 to 7, 7 to 8,
            5 to 9, 9 to 10, 10 to 11, 11 to 12, 9 to 13, 13 to 14, 14 to 15,
            15 to 16, 13 to 17, 17 to 18, 18 to 19, 19 to 20, 0 to 17
        )
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
        private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(56, 189, 248)
            textSize = 36f
        }
        private var currentFrame: JSONObject? = null

        fun setFrame(frame: JSONObject) {
            currentFrame = frame
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            canvas.drawColor(Color.rgb(15, 23, 42))
            val frame = currentFrame ?: return
            val cx = width / 2f
            val cy = height * 0.42f
            val scale = minOf(width, height) * 0.24f

            canvas.drawText(frame.optString("word"), 24f, 44f, textPaint)

            val body = frame.optJSONArray("body")
            if (body != null && body.length() >= 17) {
                paint.color = Color.rgb(56, 189, 248)
                paint.strokeWidth = 5f
                drawEdges(canvas, body, edges, cx, cy, scale, 0.2)
            }
            val left = frame.optJSONArray("left")
            if (left != null && left.length() == 21) {
                paint.color = Color.rgb(251, 146, 60)
                paint.strokeWidth = 3f
                drawEdges(canvas, left, handEdges, cx, cy, scale, 0.15)
            }
            val right = frame.optJSONArray("right")
            if (right != null && right.length() == 21) {
                paint.color = Color.rgb(192, 132, 252)
                paint.strokeWidth = 3f
                drawEdges(canvas, right, handEdges, cx, cy, scale, 0.15)
            }
        }

        private fun drawEdges(
            canvas: Canvas,
            pts: JSONArray,
            edgeList: Array<Pair<Int, Int>>,
            cx: Float,
            cy: Float,
            scale: Float,
            minConf: Double
        ) {
            for ((i, j) in edgeList) {
                val a = pts.optJSONArray(i) ?: continue
                val b = pts.optJSONArray(j) ?: continue
                if (a.optDouble(2) > minConf && b.optDouble(2) > minConf) {
                    canvas.drawLine(
                        cx + a.optDouble(0).toFloat() * scale,
                        cy + a.optDouble(1).toFloat() * scale,
                        cx + b.optDouble(0).toFloat() * scale,
                        cy + b.optDouble(1).toFloat() * scale,
                        paint
                    )
                }
            }
        }
    }

    private class KeypointOverlay(context: android.content.Context) : View(context) {
        private val edges = arrayOf(
            5 to 6, 5 to 7, 7 to 9, 6 to 8, 8 to 10, 5 to 11, 6 to 12, 11 to 12
        )
        private val handEdges = arrayOf(
            0 to 1, 1 to 2, 2 to 3, 3 to 4, 0 to 5, 5 to 6, 6 to 7, 7 to 8,
            5 to 9, 9 to 10, 10 to 11, 11 to 12, 9 to 13, 13 to 14, 14 to 15,
            15 to 16, 13 to 17, 17 to 18, 18 to 19, 19 to 20, 0 to 17
        )
        private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.CYAN
            strokeWidth = 3f
            style = Paint.Style.STROKE
        }
        private val pointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }
        private var keypoints: List<FloatArray> = emptyList()
        private var hands: List<List<FloatArray>> = emptyList()

        fun setKeypoints(points: List<FloatArray>) {
            keypoints = points
            invalidate()
        }

        fun setHands(points: List<List<FloatArray>>) {
            hands = points
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val scale = previewScale()
            val offsetX = (width - scale * SOURCE_WIDTH) / 2f
            val offsetY = (height - scale * SOURCE_HEIGHT) / 2f

            if (keypoints.size >= 17) {
                for ((first, second) in edges) {
                    val a = keypoints[first]
                    val b = keypoints[second]
                    if (a[2] > 0.45f && b[2] > 0.45f) {
                        canvas.drawLine(
                            offsetX + a[0] * SOURCE_WIDTH * scale,
                            offsetY + a[1] * SOURCE_HEIGHT * scale,
                            offsetX + b[0] * SOURCE_WIDTH * scale,
                            offsetY + b[1] * SOURCE_HEIGHT * scale,
                            linePaint
                        )
                    }
                }
                keypoints.forEachIndexed { index, point ->
                    if (point[2] > 0.45f) {
                        pointPaint.color = if (index == 9 || index == 10) {
                            Color.rgb(244, 63, 94)
                        } else {
                            Color.rgb(74, 222, 128)
                        }
                        canvas.drawCircle(
                            offsetX + point[0] * SOURCE_WIDTH * scale,
                            offsetY + point[1] * SOURCE_HEIGHT * scale,
                            if (index == 9 || index == 10) 7f else 5f,
                            pointPaint
                        )
                    }
                }
            }

            hands.forEachIndexed { handIndex, hand ->
                if (hand.size != 21) return@forEachIndexed
                val color = if (handIndex == 0) Color.rgb(251, 146, 60) else Color.rgb(192, 132, 252)
                linePaint.color = color
                pointPaint.color = color
                for ((first, second) in handEdges) {
                    val a = hand[first]
                    val b = hand[second]
                    canvas.drawLine(
                        offsetX + a[0] * SOURCE_WIDTH * scale,
                        offsetY + a[1] * SOURCE_HEIGHT * scale,
                        offsetX + b[0] * SOURCE_WIDTH * scale,
                        offsetY + b[1] * SOURCE_HEIGHT * scale,
                        linePaint
                    )
                }
                hand.forEach { point ->
                    canvas.drawCircle(
                        offsetX + point[0] * SOURCE_WIDTH * scale,
                        offsetY + point[1] * SOURCE_HEIGHT * scale,
                        3.5f,
                        pointPaint
                    )
                }
            }
            linePaint.color = Color.CYAN
        }

        private fun previewScale(): Float = maxOf(
            width / SOURCE_WIDTH,
            height / SOURCE_HEIGHT
        )

        companion object {
            private const val SOURCE_WIDTH = 480f
            private const val SOURCE_HEIGHT = 640f
        }
    }

    companion object {
        private const val PREFERENCES = "sign_translator"
        private const val SERVER_IP_KEY = "server_ip"
        private const val SERVER_PORT_KEY = "server_port"
        private const val KEYPOINT_VIEW_KEY = "keypoint_view"
        private const val AUTO_TTS_KEY = "auto_tts"
        private const val DEFAULT_SERVER_IP = "192.168.0.10"
        private const val DEFAULT_SERVER_PORT = "8000"
    }
}
