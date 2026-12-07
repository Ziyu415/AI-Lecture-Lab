extends LabBase
## Lab 4.5: Autoregressive Decoding (Temperature / Top-k / Top-p) & KV Cache Speedup
## Mode 0: Live clinical next-token distribution reshaping, nucleus truncation & weighted sampling
## Mode 1: Prefill / Decode two-stage timeline comparing O(T^2) recompute vs O(T) KV Cache reuse

enum Mode { SAMPLING, KVCACHE }

const CANDIDATES: Array = [
	{"tok": "定期随访",     "logit": 3.80},
	{"tok": "薄层CT复查",   "logit": 3.15},
	{"tok": "抗炎后复查",   "logit": 2.25},
	{"tok": "增强CT",       "logit": 1.50},
	{"tok": "PET-CT",       "logit": 0.90},
	{"tok": "穿刺活检",     "logit": 0.30},
	{"tok": "胸腔镜切除",   "logit": -0.45},
	{"tok": "无需任何处理", "logit": -1.60},
]

const KV_TOKENS: Array = [
	"患者", "右肺", "结节",   # Prompt Prefill (0..2)
	"建议", "3个月", "复查", "薄层", "胸部", "CT", "对比" # Decode (3..9)
]

var _mode: int = Mode.SAMPLING
var _temp: float = 0.80
var _top_k: int = 5
var _top_p: float = 0.90

var _raw_probs: PackedFloat64Array = PackedFloat64Array()
var _final_probs: PackedFloat64Array = PackedFloat64Array()
var _kept_mask: Array = []
var _entropy: float = 0.0
var _sampled_idx: int = 0

var _gen_step: int = 5 # 3..10 (Prefill = 3, Decode = 4..10)
var _pulse: float = 0.0
var _auto_demo := false
var _auto_timer := 0.0

var _canvas: Control
var _mode_opt: OptionButton
var _samp_box: Control
var _temp_slider: HSlider
var _temp_lbl: Label
var _topk_slider: HSlider
var _topk_lbl: Label
var _topp_slider: HSlider
var _topp_lbl: Label
var _kv_box: Control
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_21"


func get_lab_title() -> String:
	return "4.5 自回归解码与 KV Cache · 温度核采样与推理加速"


func _ready() -> void:
	_build_ui()
	_recompute_sampling()
	_update_formula()
	_update_status()


func _recompute_sampling() -> void:
	var n := CANDIDATES.size()
	_raw_probs.resize(n)
	_final_probs.resize(n)
	_kept_mask.clear()

	var t := maxf(_temp, 0.05)
	var m := -1e9
	for i in range(n):
		m = maxf(m, float(CANDIDATES[i]["logit"]) / t)
	var s := 0.0
	for i in range(n):
		_raw_probs[i] = exp(float(CANDIDATES[i]["logit"]) / t - m)
		s += _raw_probs[i]
	for i in range(n):
		_raw_probs[i] /= maxf(s, 1e-9)

	# Candidates are already sorted descending by logit
	var cum := 0.0
	var kept_sum := 0.0
	for i in range(n):
		var within_k := (i < _top_k)
		var within_p := (i == 0) or (cum < _top_p)
		var keep := within_k and within_p
		_kept_mask.append(keep)
		cum += _raw_probs[i]
		if keep:
			kept_sum += _raw_probs[i]

	_entropy = 0.0
	for i in range(n):
		if bool(_kept_mask[i]):
			_final_probs[i] = _raw_probs[i] / maxf(kept_sum, 1e-9)
			if _final_probs[i] > 1e-9:
				_entropy -= _final_probs[i] * (log(_final_probs[i]) / log(2.0))
		else:
			_final_probs[i] = 0.0


func _sample_one() -> void:
	var u := randf()
	var acc := 0.0
	for i in range(_final_probs.size()):
		acc += _final_probs[i]
		if u <= acc:
			_sampled_idx = i
			return
	_sampled_idx = 0


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 12)
	add_child(hbox)

	var canvas_panel := PanelContainer.new()
	canvas_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	canvas_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	canvas_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(Palette.PANEL_BG, Palette.PANEL_BORDER, 10, 1))
	hbox.add_child(canvas_panel)

	_canvas = Control.new()
	_canvas.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_canvas.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_canvas.draw.connect(_on_canvas_draw)
	_canvas.gui_input.connect(_on_canvas_input)
	canvas_panel.add_child(_canvas)

	var side_panel := PanelContainer.new()
	side_panel.custom_minimum_size = Vector2(288, 0)
	side_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	side_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(Palette.PANEL_BG, Palette.PANEL_BORDER, 10, 1))
	hbox.add_child(side_panel)
	sidebar_panel = side_panel

	var scroll := ScrollContainer.new()
	scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	side_panel.add_child(scroll)

	var col := VBoxContainer.new()
	col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	col.add_theme_constant_override("separation", 10)
	scroll.add_child(col)

	col.add_child(Palette.make_section_header(
		"推理机制模式",
		Palette.CYAN,
		"大模型推理的「准」与「快」",
		"解码采样控制回答的严谨度与发散度；KV Cache 决定大模型逐字输出的生成速度。",
		"[b][color=#38BDF8]一、Temperature / Top-k / Top-p[/color][/b]\n" +
		"模型每步输出整个词表的 Logits。调低温度 T（如 0.1~0.3）分布极度尖锐，适合严谨的临床病历摘要；调高 T 分布变平，鼓励头脑风暴但容易采到荒谬的尾部词（如「无需任何处理」）。Top-p（核采样）动态截断概率长尾。\n\n" +
		"[b][color=#FBBF24]二、KV Cache 推理加速[/color][/b]\n" +
		"自回归每吐 1 个新词，历史词的 K 和 V 其实纹丝不动！把历史 K/V 缓存进显存，即可把单步注意力从 O(T²) 砍到 O(T)。"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① Temperature / Top-k / Top-p", Mode.SAMPLING)
	_mode_opt.add_item("② Prefill / Decode 与 KV Cache", Mode.KVCACHE)
	_mode_opt.selected = _mode
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_mode = idx
		_samp_box.visible = (_mode == Mode.SAMPLING)
		_kv_box.visible = (_mode == Mode.KVCACHE)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_mode_opt)

	# Sampling sliders
	_samp_box = VBoxContainer.new()
	_samp_box.add_theme_constant_override("separation", 6)
	col.add_child(_samp_box)

	var th: Dictionary = Palette.make_param_header(
		"温度 Temperature T",
		Palette.GOLD,
		"Softmax 温度缩放",
		"T → 0 退化为贪心解码；T > 1 拉平概率分布，增加随机性与幻觉风险。",
		"医学问答建议 T = 0.1 ~ 0.4；创意写作可用 T = 0.8 ~ 1.2。"
	)
	_samp_box.add_child(th["row"])
	_temp_lbl = th["value_label"]
	_temp_lbl.text = "0.80"

	_temp_slider = HSlider.new()
	_temp_slider.min_value = 0.10
	_temp_slider.max_value = 2.40
	_temp_slider.step = 0.05
	_temp_slider.value = _temp
	_temp_slider.value_changed.connect(func(v: float) -> void:
		_temp = v
		_temp_lbl.text = "%.2f" % v
		_recompute_sampling()
		_update_formula()
		_update_status()
		pulse_symbol("temp", 0.45)
		_canvas.queue_redraw()
	)
	_samp_box.add_child(_temp_slider)

	var kh: Dictionary = Palette.make_param_header(
		"Top-k 截断数",
		Palette.CYAN,
		"固定截断候选数量",
		"只允许概率排名前 k 的候选词参与采样。",
		"k=1 等价于贪心解码；调大 k 会放行更多低概率候选词。"
	)
	_samp_box.add_child(kh["row"])
	_topk_lbl = kh["value_label"]
	_topk_lbl.text = "5"

	_topk_slider = HSlider.new()
	_topk_slider.min_value = 1.0
	_topk_slider.max_value = 8.0
	_topk_slider.step = 1.0
	_topk_slider.value = float(_top_k)
	_topk_slider.value_changed.connect(func(v: float) -> void:
		_top_k = int(v)
		_topk_lbl.text = str(_top_k)
		_recompute_sampling()
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_samp_box.add_child(_topk_slider)

	var ph: Dictionary = Palette.make_param_header(
		"Top-p 核概率阈值",
		Palette.EMERALD,
		"Nucleus 核采样",
		"动态挑选累计概率刚好达到 p 的最小候选集合，自动适应分布尖锐或平坦。",
		"[b][color=#34D399]为什么 Top-p 比固定 Top-k 更聪明？[/color][/b]\n当模型非常确定答案时，前 1~2 个词概率之和已达 0.90，Top-p 自动收紧候选集；当有多种合理鉴别诊断时，自动放宽候选集。"
	)
	_samp_box.add_child(ph["row"])
	_topp_lbl = ph["value_label"]
	_topp_lbl.text = "0.90"

	_topp_slider = HSlider.new()
	_topp_slider.min_value = 0.20
	_topp_slider.max_value = 1.00
	_topp_slider.step = 0.05
	_topp_slider.value = _top_p
	_topp_slider.value_changed.connect(func(v: float) -> void:
		_top_p = v
		_topp_lbl.text = "%.2f" % v
		_recompute_sampling()
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_samp_box.add_child(_topp_slider)

	# KV Cache info box
	_kv_box = VBoxContainer.new()
	_kv_box.visible = false
	col.add_child(_kv_box)
	_kv_box.add_child(Palette.make_hint_label("提示：连续按「执行一步」或开启自动演示，对比每生成 1 个临床词时，无缓存的全量重算 vs KV Cache 的增量复用！"))

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "采样 / 下一步"
	step_btn.focus_mode = Control.FOCUS_NONE
	step_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	step_btn.pressed.connect(step_forward)
	btn_row.add_child(step_btn)

	var rst_btn := Button.new()
	rst_btn.text = "重置"
	rst_btn.focus_mode = Control.FOCUS_NONE
	rst_btn.pressed.connect(reset_lab)
	btn_row.add_child(rst_btn)

	_auto_btn = Button.new()
	_auto_btn.text = "▶ 自动演示"
	_auto_btn.toggle_mode = true
	_auto_btn.focus_mode = Control.FOCUS_NONE
	_auto_btn.toggled.connect(func(v: bool) -> void:
		_auto_demo = v
		_auto_timer = 0.0
		_auto_btn.text = "⏸ 暂停演示" if v else "▶ 自动演示"
	)
	col.add_child(_auto_btn)

	var sp_panel := PanelContainer.new()
	sp_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(Color(0.06, 0.09, 0.16, 0.92), Palette.PANEL_BORDER, 8, 1))
	col.add_child(sp_panel)

	_status_lbl = Label.new()
	_status_lbl.add_theme_font_size_override("font_size", 12)
	_status_lbl.add_theme_color_override("font_color", Palette.TEXT_MAIN)
	_status_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	sp_panel.add_child(_status_lbl)


func _process(delta: float) -> void:
	_pulse += delta * 2.4
	if _auto_demo:
		_auto_timer += delta
		if _mode == Mode.SAMPLING:
			# Smoothly sweep temperature and periodically sample
			_temp = 0.15 + 1.15 * (1.0 - cos(_pulse * 0.42))
			_temp_slider.set_value_no_signal(_temp)
			_temp_lbl.text = "%.2f" % _temp
			_recompute_sampling()
			if _auto_timer >= 1.1:
				_auto_timer = 0.0
				_sample_one()
			_update_formula()
			_update_status()
		else:
			if _auto_timer >= 0.85:
				_auto_timer = 0.0
				step_forward()
	_canvas.queue_redraw()


func step_forward() -> void:
	if _mode == Mode.SAMPLING:
		_sample_one()
		pulse_symbol("p", 0.5)
	else:
		_gen_step += 1
		if _gen_step > KV_TOKENS.size():
			_gen_step = 3
		pulse_symbol("kv", 0.5)
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_temp = 0.80
	_temp_slider.set_value_no_signal(0.80)
	_temp_lbl.text = "0.80"
	_top_k = 5
	_topk_slider.set_value_no_signal(5.0)
	_topk_lbl.text = "5"
	_top_p = 0.90
	_topp_slider.set_value_no_signal(0.90)
	_topp_lbl.text = "0.90"
	_sampled_idx = 0
	_gen_step = 5
	_recompute_sampling()
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _kv_recompute_ops(t: int) -> int:
	# Total attention pairs across prefill (3) + decode steps 4..t without cache
	var ops := 3 * 3
	for step in range(4, t + 1):
		ops += step * step
	return ops


func _kv_cached_ops(t: int) -> int:
	# Prefill (3*3) + each decode step only computes 1 * step
	var ops := 3 * 3
	for step in range(4, t + 1):
		ops += step
	return ops


func _update_status() -> void:
	if _mode == Mode.SAMPLING:
		var kept := 0
		for b in _kept_mask:
			if bool(b):
				kept += 1
		_status_lbl.text = "保留候选词：%d / %d  |  分布熵 H = %.2f bits\n最近一次采样：「%s」\n%s" % [
			kept, CANDIDATES.size(), _entropy, CANDIDATES[_sampled_idx]["tok"],
			"分布极度集中，适合严谨临床决策。" if _entropy < 1.1 else ("分布较分散，注意长尾词幻觉风险！" if _entropy > 2.2 else "兼顾合理备选方案与临床稳健性。")
		]
	else:
		var no_c := _kv_recompute_ops(_gen_step)
		var wi_c := _kv_cached_ops(_gen_step)
		var speed := float(no_c) / float(maxi(wi_c, 1))
		var phase := "Prefill 预填充阶段" if _gen_step <= 3 else "Decode 逐词生成阶段（第 %d 词）" % _gen_step
		_status_lbl.text = "%s\n无缓存累计计算量：%d 格\nKV Cache 累计计算量：%d 格\n当前累计加速比：%.2f×" % [
			phase, no_c, wi_c, speed
		]


func _update_formula() -> void:
	if _mode == Mode.SAMPLING:
		var kept := 0
		for b in _kept_mask:
			if bool(b):
				kept += 1
		var tokens: Array = [
			{"key": "p", "text": "p_i = exp(z_i / ", "color": Palette.HEX_CYAN},
			{"key": "temp", "text": "T", "color": Palette.HEX_GOLD},
			{"key": "den", "text": ") / Σ exp(z_j / T),   ", "color": Palette.HEX_CYAN},
			{"key": "nuc", "text": "Σ_{i∈V_p} p_i ≥ p", "color": Palette.HEX_EMERALD},
		]
		var sub := "T = %.2f  |  Top-k = %d  |  Top-p = %.2f  |  Kept = %d  |  H(p) = %.2f bits" % [
			_temp, _top_k, _top_p, kept, _entropy
		]
		var detail := "[b][color=#FBBF24]一、温度 T 的数学作用[/color][/b]\n" + \
			"Logit 除以 T：T < 1 放大差距让赢家通吃；T > 1 缩小差距拉平分布。\n\n" + \
			"[b][color=#34D399]二、Top-k 与 Top-p 联合过滤[/color][/b]\n" + \
			"先按概率从高到低排好队，丢弃掉尾部极低概率的噪声词，再把保留下来的词重新归一化为 100% 参与抽样。"
		emit_formula("Decoding · 温度缩放与核采样", tokens, sub, "", "调节温度 T 与核截断 Top-p，在临床严谨性与回答多样性之间精确平衡。", detail)
	else:
		var no_c := _kv_recompute_ops(_gen_step)
		var wi_c := _kv_cached_ops(_gen_step)
		var tokens: Array = [
			{"key": "kv", "text": "K_{1:t} = [K_cache, k_t],  V_{1:t} = [V_cache, v_t],  ", "color": Palette.HEX_GOLD},
			{"key": "att", "text": "o_t = Softmax(q_t·K_{1:t}^T / √d)·V_{1:t}", "color": Palette.HEX_CYAN},
		]
		var sub := "Step t = %d  |  No-Cache Ops = %d  vs  KV-Cache Ops = %d  |  Speedup = %.2fx" % [
			_gen_step, no_c, wi_c, float(no_c) / float(maxi(wi_c, 1))
		]
		var detail := "[b][color=#FBBF24]Prefill vs Decode 两阶段本质区别[/color][/b]\n" + \
			"• [b]Prefill（首字延迟 TTFT）[/b]：把用户输入的完整病历 Prompt 一次性并行算出全部 K/V 存入缓存，属于[color=#38BDF8]计算密集型[/color]。\n" + \
			"• [b]Decode（逐字吐出）[/b]：每步只算新词的 1 个向量 q_t，反复读取庞大的 KV Cache，属于[color=#FBBF24]显存带宽密集型[/color]——这也是 3.5 节 GQA/MLA 要拼命压缩 KV Cache 的直接原因！"
		emit_formula("KV Cache · 增量注意力复用", tokens, sub, "", "缓存历史键/值矩阵，将单步生成计算复杂度从 O(T^2) 降至 O(T)。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return
	if _mode == Mode.SAMPLING:
		_draw_sampling(sz)
	else:
		_draw_kvcache(sz)


func _draw_sampling(sz: Vector2) -> void:
	var pad := 16.0
	var prompt_r := Rect2(pad, 14.0, sz.x - pad * 2.0, 44.0)
	_canvas.draw_rect(prompt_r, Color(0.10, 0.14, 0.24, 0.95), true)
	_canvas.draw_rect(prompt_r, Palette.CYAN, false, 1.4)
	var picked: String = str(CANDIDATES[_sampled_idx]["tok"])
	Palette.draw_text(_canvas, Palette.font_bold, prompt_r.position + Vector2(12, 27), "临床上下文：「CT 示右肺下叶 7mm 磨玻璃结节，建议 ", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color.WHITE)
	Palette.draw_text(_canvas, Palette.font_bold, prompt_r.position + Vector2(364, 27), "[ %s ]」" % picked, HORIZONTAL_ALIGNMENT_LEFT, -1, 14, Palette.GOLD)

	var top_y := 78.0
	var row_h := (sz.y - top_y - 34.0) / float(CANDIDATES.size())
	var label_w := 124.0
	var bar_max_w := sz.x - pad * 2.0 - label_w - 135.0

	for i in range(CANDIDATES.size()):
		var c: Dictionary = CANDIDATES[i]
		var kept: bool = bool(_kept_mask[i])
		var p_show := _final_probs[i] if kept else _raw_probs[i]
		var is_picked := (i == _sampled_idx)
		var ry := top_y + float(i) * row_h

		var col := Palette.GOLD if is_picked else (Palette.EMERALD if i < 2 else Palette.CYAN)
		if not kept:
			col = Color(0.55, 0.25, 0.30, 0.45)

		Palette.draw_text(_canvas, Palette.font_bold if kept else Palette.font_ui, Vector2(pad, ry + row_h * 0.62), str(c["tok"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 12, col if kept else Palette.TEXT_DIM)

		var bx := pad + label_w
		var bh := maxf(16.0, row_h - 10.0)
		var by := ry + (row_h - bh) * 0.5
		_canvas.draw_rect(Rect2(bx, by, bar_max_w, bh), Color(0.08, 0.11, 0.18, 0.85), true)
		var bw := clampf(p_show, 0.0, 1.0) * bar_max_w
		_canvas.draw_rect(Rect2(bx, by, maxf(3.0, bw), bh), col, true)
		if is_picked:
			_canvas.draw_rect(Rect2(bx, by, maxf(3.0, bw), bh), Color.WHITE, false, 1.8)

		var tag := "%.1f%%" % (_final_probs[i] * 100.0) if kept else "✕ 截断 (原%.1f%%)" % (_raw_probs[i] * 100.0)
		if is_picked:
			tag += "  ★采样命中"
		Palette.draw_text(_canvas, Palette.font_math, Vector2(bx + bar_max_w + 10.0, by + bh * 0.72), tag, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD if is_picked else (Color.WHITE if kept else Palette.CORAL))

	Palette.draw_text(_canvas, Palette.font_ui, Vector2(pad, sz.y - 12.0), "调节右侧 Temperature / Top-k / Top-p 实时重塑概率条；点击画布或「采样」抽取下一词。", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)


func _draw_kvcache(sz: Vector2) -> void:
	var pad := 16.0
	var n_max := KV_TOKENS.size()

	# Top token sequence ribbon showing Prefill (0..2) vs Generated Decode (3.._gen_step-1)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 22.0), "当前生成进度（蓝=Prompt 预填充 Prefill，绿=已生成 Decode，金=当前步新词）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)
	var tw := (sz.x - pad * 2.0 - float(n_max - 1) * 5.0) / float(n_max)
	for i in range(n_max):
		var tx := pad + float(i) * (tw + 5.0)
		var r := Rect2(tx, 30.0, tw, 28.0)
		var is_prefill := (i < 3)
		var is_cur := (i == _gen_step - 1)
		var active := (i < _gen_step)
		var col := Palette.GOLD if is_cur else (Palette.CYAN if is_prefill else (Palette.EMERALD if active else Palette.PANEL_BORDER))
		_canvas.draw_rect(r, Color(col.r * 0.25, col.g * 0.25, col.b * 0.25, 0.94) if active else Color(0.07, 0.10, 0.16, 0.55), true)
		_canvas.draw_rect(r, col, false, 1.8 if is_cur else 1.2)
		Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(6, 19), str(KV_TOKENS[i]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE if active else Palette.TEXT_DIM)

	# Side-by-side comparison matrices: Left = No KV Cache, Right = With KV Cache
	var top_y := 74.0
	var col_w := (sz.x - pad * 3.0) * 0.5
	var box_h := sz.y - top_y - 16.0

	for side in range(2):
		var px := pad + float(side) * (col_w + pad)
		var panel_r := Rect2(px, top_y, col_w, box_h)
		var is_cached := (side == 1)
		_canvas.draw_rect(panel_r, Color(0.06, 0.09, 0.16, 0.92), true)
		_canvas.draw_rect(panel_r, Palette.EMERALD if is_cached else Palette.CORAL, false, 1.5)

		var title := "② 开启 KV Cache：单步 O(T) 仅算最新一行" if is_cached else "① 无 KV Cache：每步重算完整下三角 O(T²)"
		Palette.draw_text(_canvas, Palette.font_bold, panel_r.position + Vector2(10, 20), title, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD if is_cached else Palette.CORAL)

		var g_sz := minf(col_w - 36.0, box_h - 86.0)
		var gx := px + (col_w - g_sz) * 0.5
		var gy := top_y + 32.0
		var cell := g_sz / float(n_max)

		for r in range(n_max):
			for c in range(n_max):
				var cr := Rect2(gx + float(c) * cell + 1.0, gy + float(r) * cell + 1.0, cell - 2.0, cell - 2.0)
				if c > r or r >= _gen_step:
					_canvas.draw_rect(cr, Color(0.09, 0.12, 0.19, 0.35), true)
					continue
				if not is_cached:
					# Every row 0.._gen_step-1 recomputed in coral/red!
					var is_new_row := (r == _gen_step - 1)
					var fc := Palette.GOLD if is_new_row else Color(0.88, 0.28, 0.38, 0.80)
					_canvas.draw_rect(cr, fc, true)
				else:
					# Previous rows are cached (dim gold), ONLY newest row is freshly computed (bright emerald)!
					var is_new_row := (r == _gen_step - 1) or (_gen_step <= 3)
					var fc := Palette.EMERALD if is_new_row else Color(0.75, 0.60, 0.18, 0.32)
					_canvas.draw_rect(cr, fc, true)

		var ops := _kv_cached_ops(_gen_step) if is_cached else _kv_recompute_ops(_gen_step)
		var desc := "复用淡金历史 K/V 缓存，本步仅算 %d 格（累计 %d 格）" % [_gen_step, ops] if is_cached else "红色区域全部重复浪费计算！本步算 %d 格（累计 %d 格）" % [_gen_step * (_gen_step + 1) / 2, ops]
		Palette.draw_text(_canvas, Palette.font_ui, Vector2(px + 10, gy + g_sz + 24.0), desc, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD if is_cached else Palette.CORAL)
