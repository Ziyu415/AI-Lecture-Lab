extends LabBase
## Lab 3.1: Self-Attention — Q / K / V Scaled Dot-Product Attention,
## Interactive Token Attention Arcs, N x N Heatmap, and 1/sqrt(d_k) Saturation Demo.

var _canvas: Control
var _sent_opt: OptionButton
var _dk_slider: HSlider
var _dk_lbl: Label
var _chk_scale: CheckButton
var _auto_btn: Button
var _detail_rtl: RichTextLabel

var _sent_idx: int = 0
var _query_idx: int = 5     # Default focus on "阿莫西林" looking back at "青霉素" & "过敏"
var _hover_key: int = -1
var _dk: int = 64
var _use_scale: bool = true
var _auto_demo: bool = false
var _auto_timer: float = 0.0

var _tokens: Array[String] = []
var _q_vecs: Array = []
var _k_vecs: Array = []
var _raw_scores: Array = []   # N x N raw dot products scaled by sqrt(d_k/4) to reflect real dim variance
var _attn_weights: Array = [] # N x N softmax probabilities

var _token_rects: Array[Rect2] = []
var _heat_rect := Rect2()

const SENTENCES: Array = [
	{
		"name": "① 临床过敏用药",
		"tokens": ["患者", "对", "青霉素", "过敏", "禁用", "阿莫西林"],
		# Hand-crafted 4D semantic Q/K vectors so attention weights mirror true clinical meaning!
		"q": [
			[1.2, 0.2, 0.1, 0.1],
			[0.3, 0.8, 0.1, 0.2],
			[0.2, 0.3, 1.5, 0.4],
			[0.4, 0.2, 1.4, 1.1],
			[0.1, 0.2, 1.2, 1.5],
			[0.1, 0.1, 1.6, 1.3]
		],
		"k": [
			[1.3, 0.3, 0.1, 0.1],
			[0.2, 1.0, 0.1, 0.1],
			[0.2, 0.2, 1.7, 0.6],
			[0.3, 0.2, 1.3, 1.6],
			[0.1, 0.2, 0.8, 1.2],
			[0.1, 0.1, 1.1, 0.8]
		]
	},
	{
		"name": "② 影像指代消歧",
		"tokens": ["肿瘤", "紧邻", "血管", "因此", "它", "难以", "切除"],
		"q": [
			[1.5, 0.2, 0.2, 0.1],
			[0.6, 1.2, 0.6, 0.2],
			[0.3, 0.4, 1.4, 0.2],
			[0.2, 0.5, 0.2, 1.0],
			[1.6, 0.2, 0.4, 0.5],
			[1.0, 0.3, 0.3, 1.3],
			[1.4, 0.2, 0.6, 1.2]
		],
		"k": [
			[1.7, 0.2, 0.2, 0.4],
			[0.4, 1.1, 0.4, 0.2],
			[0.3, 0.4, 1.5, 0.3],
			[0.2, 0.4, 0.2, 0.9],
			[0.9, 0.2, 0.3, 0.4],
			[0.6, 0.2, 0.2, 1.2],
			[1.1, 0.2, 0.4, 1.1]
		]
	}
]


func get_lab_id() -> String:
	return "lab_11"


func get_lab_title() -> String:
	return "3.1 自注意力机制 · Q/K/V 与缩放点积"


func _ready() -> void:
	_build_ui()
	_load_sentence(0)


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left: Attention Arcs + Interactive Heatmap Matrix ---
	var stage_panel := PanelContainer.new()
	stage_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	stage_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	stage_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.048, 0.066, 0.112, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	hbox.add_child(stage_panel)

	var wrap := Control.new()
	wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	stage_panel.add_child(wrap)

	_canvas = Control.new()
	_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_canvas.clip_contents = true
	_canvas.mouse_filter = Control.MOUSE_FILTER_STOP
	_canvas.draw.connect(_on_canvas_draw)
	_canvas.gui_input.connect(_on_canvas_input)
	wrap.add_child(_canvas)

	var c_help := HelpBadge.new(
		"如何交互看懂自注意力",
		"点击上方任意词元作为 Query，或悬停右侧 N×N 热力图单元格查看精确得分与权重！",
		"[b][color=#38BDF8]O(1) 步直达的全局长程联系[/color][/b]\n对比第二幕 2.2 的 RNN（第 6 步必须隔着 5 层递归才能看到第 1 步），自注意力让句子里任意两个词直接做向量点积 [b]q_i · k_j[/b]：\n• 点击「阿莫西林」或「禁用」，立刻看到粗亮的金色注意力弧线直接跨越距离连回「青霉素」和「过敏」。\n• 关闭右侧的「1/√d_k 缩放」并把 d_k 拉大，能亲眼看到 Softmax 饱和崩溃成 one-hot（梯度消失）！"
	)
	c_help.anchor_left = 1.0
	c_help.anchor_right = 1.0
	c_help.offset_left = -28
	c_help.offset_right = -6
	c_help.offset_top = 6
	c_help.offset_bottom = 28
	wrap.add_child(c_help)

	# --- Right Sidebar: Compact 280px ---
	var side_panel := PanelContainer.new()
	side_panel.custom_minimum_size = Vector2(280, 0)
	side_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	hbox.add_child(side_panel)
	sidebar_panel = side_panel

	var scroll := ScrollContainer.new()
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	side_panel.add_child(scroll)

	var svb := VBoxContainer.new()
	svb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	svb.add_theme_constant_override("separation", 8)
	scroll.add_child(svb)

	svb.add_child(Palette.make_section_header(
		"临床例句选择", Palette.CYAN,
		"Q / K / V 三重角色",
		"每个词通过三套投影矩阵扮演三个角色：Query（找什么）、Key（我是谁）、Value（我带的信息）。",
		"[b][color=#38BDF8]图书馆查资料类比[/color][/b]\n• [color=#FBBF24][b]Query (Q)[/b][/color]：当前词举手发问「我需要关注谁？」\n• [color=#38BDF8][b]Key (K)[/b][/color]：每个词亮出标签「我提供哪类信息？」\n• [color=#34D399][b]Value (V)[/b][/color]：每个词真正携带的内容；最终输出就是按注意力概率 α_ij 对所有 Value 加权求和！"
	))

	_sent_opt = Palette.make_option_button()
	for i in range(SENTENCES.size()):
		_sent_opt.add_item(str(SENTENCES[i]["name"]), i)
	_sent_opt.select(0)
	_sent_opt.item_selected.connect(_load_sentence)
	svb.add_child(_sent_opt)

	svb.add_child(HSeparator.new())

	var dk_hdr := Palette.make_param_header(
		"向量维度 d_k", Palette.VIOLET,
		"为什么要除以 √d_k？",
		"高维点积的方差与 d_k 成正比；不除以 √d_k 会导致 Softmax 极端饱和、梯度归零！",
		"[b][color=#A78BFA]方差推导直觉[/color][/b]\n若 q 和 k 的每个分量独立满足均值 0、方差 1，则 d_k 维点积 q·k 的方差正好是 [b]d_k[/b]（标准差为 √d_k）。\n当 d_k=128 时，点积轻易飙到 ±20，送进 Softmax 后最大值变成 0.99999、其余全是 0.00000，进入梯度几乎为 0 的平坦区！\n除以 [b]√d_k[/b] 恰好把方差拉回 1，保证训练稳定。"
	)
	svb.add_child(dk_hdr["row"])
	_dk_lbl = dk_hdr["value_label"]

	_dk_slider = HSlider.new()
	_dk_slider.min_value = 4
	_dk_slider.max_value = 256
	_dk_slider.step = 4
	_dk_slider.value = _dk
	_dk_slider.value_changed.connect(func(v: float) -> void:
		_dk = int(v)
		_recompute_attention()
		pulse_symbol("scale", 0.75)
	)
	svb.add_child(_dk_slider)

	var t_sc := Palette.make_toggle_with_help(
		"开启 1/√d_k 缩放", true,
		"关闭缩放看 Softmax 饱和",
		"取消勾选并拉高 d_k，立刻看到热力图坍缩成刺眼的 1.00 / 0.00 尖峰！",
		"试试把 d_k 拉到 128 以上，然后反复开关「1/√d_k 缩放」，观察当前行的注意力分布如何从“平滑合理分配”瞬间崩塌为“赢家通吃”。"
	)
	_chk_scale = t_sc["check"]
	_chk_scale.toggled.connect(func(v: bool) -> void:
		_use_scale = v
		_recompute_attention()
		pulse_symbol("scale", 0.85)
	)
	svb.add_child(t_sc["row"])

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	svb.add_child(btn_row)

	_auto_btn = Button.new()
	_auto_btn.text = "▶ 自动演示"
	_auto_btn.toggle_mode = true
	_auto_btn.focus_mode = Control.FOCUS_NONE
	_auto_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_auto_btn.toggled.connect(func(v: bool) -> void:
		_auto_demo = v
		_auto_timer = 0.0
		_auto_btn.text = "⏸ 暂停" if v else "▶ 自动演示"
		if v:
			step_forward()
	)
	btn_row.add_child(_auto_btn)

	var b_step := Button.new()
	b_step.text = "下个 Query"
	b_step.focus_mode = Control.FOCUS_NONE
	b_step.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_step.pressed.connect(step_forward)
	btn_row.add_child(b_step)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("当前 Query 聚合明细", Palette.GOLD))

	_detail_rtl = RichTextLabel.new()
	_detail_rtl.bbcode_enabled = true
	_detail_rtl.fit_content = true
	_detail_rtl.scroll_active = false
	_detail_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_detail_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_detail_rtl)


func _load_sentence(idx: int) -> void:
	_sent_idx = idx
	var data: Dictionary = SENTENCES[idx]
	_tokens.clear()
	for t in data["tokens"]:
		_tokens.append(str(t))
	_q_vecs = data["q"]
	_k_vecs = data["k"]
	_query_idx = _tokens.size() - 1 if idx == 0 else 4
	_hover_key = -1
	_recompute_attention()


func _recompute_attention() -> void:
	_dk_lbl.text = "d_k = %d" % _dk
	var n := _tokens.size()
	_raw_scores.clear()
	_attn_weights.clear()

	# Scale raw 4D dot product by sqrt(d_k / 4.0) to accurately simulate d_k-dimensional variance growth!
	var dim_amp := sqrt(float(_dk) / 4.0)
	var denom := sqrt(float(_dk)) if _use_scale else 1.0

	for i in range(n):
		var qi: Array = _q_vecs[i]
		var r_row := PackedFloat64Array()
		var s_row := PackedFloat64Array()
		r_row.resize(n)
		s_row.resize(n)
		var max_s := -1e9
		for j in range(n):
			var kj: Array = _k_vecs[j]
			var dot := 0.0
			for d in range(qi.size()):
				dot += float(qi[d]) * float(kj[d])
			var raw_v := dot * dim_amp
			r_row[j] = raw_v
			var sc := raw_v / denom * 2.2
			s_row[j] = sc
			max_s = maxf(max_s, sc)
		var exp_sum := 0.0
		var p_row := PackedFloat64Array()
		p_row.resize(n)
		for j in range(n):
			var ev := exp(clampf(float(s_row[j]) - max_s, -40.0, 0.0))
			p_row[j] = ev
			exp_sum += ev
		for j in range(n):
			p_row[j] /= maxf(exp_sum, 1e-12)
		_raw_scores.append(r_row)
		_attn_weights.append(p_row)

	_update_detail_and_formula()
	_canvas.queue_redraw()


func step_forward() -> void:
	_query_idx = (_query_idx + 1) % _tokens.size()
	pulse_symbol("qk", 0.7)
	pulse_symbol("v", 0.7)
	_update_detail_and_formula()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	if _auto_btn != null:
		_auto_btn.set_pressed_no_signal(false)
		_auto_btn.text = "▶ 自动演示"
	_dk = 64
	_use_scale = true
	_dk_slider.set_value_no_signal(64)
	_chk_scale.set_pressed_no_signal(true)
	_load_sentence(_sent_idx)


func _process(delta: float) -> void:
	if not _auto_demo:
		return
	_auto_timer += delta
	if _auto_timer >= 1.55:
		_auto_timer = 0.0
		step_forward()


func _update_detail_and_formula() -> void:
	var n := _tokens.size()
	var p_row: PackedFloat64Array = _attn_weights[_query_idx]
	var r_row: PackedFloat64Array = _raw_scores[_query_idx]
	var best_j := 0
	var max_p := -1.0
	var ent := 0.0
	for j in range(n):
		var pj := float(p_row[j])
		if pj > max_p:
			max_p = pj
			best_j = j
		if pj > 1e-9:
			ent += -pj * log(pj)

	var lines := "[color=%s]当前 Query: 「%s」 (i=%d)[/color]\n" % [Palette.HEX_GOLD, _tokens[_query_idx], _query_idx + 1]
	lines += "最关注 Key: [b][color=%s]「%s」 (%.1f%%)[/color][/b]\n" % [Palette.HEX_CYAN, _tokens[best_j], max_p * 100.0]
	for j in range(n):
		var col := Palette.HEX_CYAN if j == best_j else Palette.HEX_TEXT
		lines += "[color=%s]%s[/color]: q·k=%.1f → α=%.2f\n" % [col, _tokens[j], float(r_row[j]), float(p_row[j])]
	if not _use_scale and max_p > 0.96:
		lines += "[color=%s]⚠ Softmax 饱和！梯度趋近于 0[/color]" % Palette.HEX_CORAL
	_detail_rtl.text = lines

	emit_formula(
		"缩放点积自注意力 · Scaled Dot-Product Attention",
		[
			{"key": "out", "text": "Attn(Q,K,V) = softmax( ", "color": Palette.HEX_TEXT},
			{"key": "qk", "text": "Q·Kᵀ", "color": Palette.HEX_GOLD},
			{"key": "scale", "text": " / √d_k" if _use_scale else " (未缩放!)", "color": Palette.HEX_VIOLET if _use_scale else Palette.HEX_CORAL},
			{"key": "", "text": " ) · ", "color": Palette.HEX_TEXT},
			{"key": "v", "text": "V", "color": Palette.HEX_EMERALD}
		],
		"[color=%s]d_k=%d[/color]  [color=%s]√d_k=%.1f[/color]  [color=%s]max(α)=%.2f[/color]  [color=%s]H(α)=%.2f[/color]" % [
			Palette.HEX_VIOLET, _dk, Palette.HEX_TEXT, sqrt(float(_dk)),
			Palette.HEX_CORAL if (not _use_scale and max_p > 0.96) else Palette.HEX_CYAN, max_p,
			Palette.HEX_EMERALD, ent
		],
		"每个词通过 Q·Kᵀ 在 O(1) 步内与全句所有词计算相关性，再加权汇聚 V。",
		"Transformer 的核心引擎：用向量点积动态决定每个词该从哪些上下文词中汲取信息。",
		"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [color=#FBBF24][b]Q · Kᵀ[/b][/color]：计算句中任意两词之间的相关性打分矩阵（N×N）。\n• [color=#A78BFA][b]1 / √d_k[/b][/color]：方差归一化因子，防止高维点积数值过大导致 Softmax 梯度消失。\n• [b]softmax(·)[/b]：将每一行相关性分数归一为和为 1 的概率权重 α_ij。\n• [color=#34D399][b]V[/b][/color]（Value 矩阵）：按注意力权重加权求和 Σ_j α_ij v_j，生成融合了全局上下文的新词向量。"
	)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb: InputEventMouseButton = event
		if mb.button_index == MOUSE_BUTTON_LEFT and mb.pressed:
			for i in range(_token_rects.size()):
				if _token_rects[i].has_point(mb.position):
					_query_idx = i
					pulse_symbol("qk", 0.7)
					_update_detail_and_formula()
					_canvas.queue_redraw()
					return
			if _heat_rect.has_point(mb.position):
				var n := _tokens.size()
				var cell := _heat_rect.size.x / float(n)
				var r := clampi(int((mb.position.y - _heat_rect.position.y) / cell), 0, n - 1)
				_query_idx = r
				_update_detail_and_formula()
				_canvas.queue_redraw()
	elif event is InputEventMouseMotion:
		var mm: InputEventMouseMotion = event
		var new_hk := -1
		if _heat_rect.has_point(mm.position):
			var n := _tokens.size()
			var cell := _heat_rect.size.x / float(n)
			new_hk = clampi(int((mm.position.x - _heat_rect.position.x) / cell), 0, n - 1)
		if new_hk != _hover_key:
			_hover_key = new_hk
			_canvas.queue_redraw()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 120.0 or sz.y < 120.0:
		return

	var n := _tokens.size()
	var left_w := sz.x * 0.56

	# --- Left Zone: Token Chips + Curved Glowing Attention Arcs ---
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16, 24), "① 全局注意力连线（点击任意词切换 Query）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)

	var pad_x := 20.0
	var usable_w := left_w - pad_x * 2.0
	var chip_w := minf((usable_w - float(n - 1) * 8.0) / float(n), 82.0)
	var gap := (usable_w - chip_w * float(n)) / float(maxi(n - 1, 1))
	var chip_y := sz.y * 0.62
	var chip_h := 36.0

	_token_rects.clear()
	for i in range(n):
		var rx := pad_x + float(i) * (chip_w + gap)
		_token_rects.append(Rect2(Vector2(rx, chip_y), Vector2(chip_w, chip_h)))

	# Draw curved arcs from Query token to every Key token
	var p_row: PackedFloat64Array = _attn_weights[_query_idx]
	var q_center := Vector2(_token_rects[_query_idx].get_center().x, chip_y)
	for j in range(n):
		var weight := float(p_row[j])
		if weight < 0.015:
			continue
		var k_center := Vector2(_token_rects[j].get_center().x, chip_y)
		var span := absf(k_center.x - q_center.x)
		var arc_h := 44.0 + span * 0.48
		if j == _query_idx:
			# Self-loop arc
			var loop_pts := PackedVector2Array()
			for s in range(17):
				var ang := lerpf(PI * 0.15, PI * 0.85, float(s) / 16.0)
				loop_pts.append(q_center + Vector2(cos(ang) * 20.0, -sin(ang) * 38.0))
			Palette.draw_glow_polyline(_canvas, loop_pts, Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, clampf(weight * 1.4, 0.2, 1.0)), 1.5 + weight * 4.5, 0.30)
		else:
			var pts := PackedVector2Array()
			for s in range(21):
				var t := float(s) / 20.0
				var px := lerpf(q_center.x, k_center.x, t)
				var py := chip_y - sin(t * PI) * arc_h
				pts.append(Vector2(px, py))
			var col := Palette.GOLD.lerp(Palette.CYAN, clampf(weight * 1.2, 0.0, 1.0))
			col.a = clampf(0.18 + weight * 1.15, 0.15, 1.0)
			Palette.draw_glow_polyline(_canvas, pts, col, 1.2 + weight * 5.2, 0.32)

		# Weight percentage pill below each key token
		var bar_w := chip_w * clampf(weight, 0.0, 1.0)
		var bar_r := Rect2(Vector2(_token_rects[j].position.x, chip_y + chip_h + 8.0), Vector2(bar_w, 8.0))
		_canvas.draw_rect(Rect2(Vector2(_token_rects[j].position.x, chip_y + chip_h + 8.0), Vector2(chip_w, 8.0)), Color(0.10, 0.14, 0.22, 1.0), true)
		_canvas.draw_rect(bar_r, Palette.EMERALD, true)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(_token_rects[j].position.x + 8.0, chip_y + chip_h + 30.0), "%d%%" % int(round(weight * 100.0)), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD if weight > 0.22 else Palette.TEXT_MUTED)

	# Draw Token Chips
	for i in range(n):
		var r: Rect2 = _token_rects[i]
		var is_q := (i == _query_idx)
		var w_val := float(p_row[i])
		var bg := Color(0.16, 0.24, 0.36, 0.96) if is_q else Color(0.08, 0.12, 0.20, 0.95).lerp(Color(0.10, 0.32, 0.45, 1.0), w_val)
		var bd := Palette.GOLD if is_q else (Palette.CYAN if w_val > 0.22 else Palette.PANEL_BORDER)
		_canvas.draw_rect(r, bg, true)
		_canvas.draw_rect(r, bd, false, 2.2 if is_q else 1.2)
		Palette.draw_text(_canvas, Palette.font_bold if is_q else Palette.font_ui, r.position + Vector2(8.0, 23.0), _tokens[i], HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD if is_q else Color.WHITE)
		if is_q:
			Palette.draw_text(_canvas, Palette.font_math, Vector2(r.position.x + 12.0, chip_y + chip_h + 48.0), "▲ Query", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)

	# --- Right Zone: N x N Attention Heatmap Matrix ---
	var h_side := minf(sz.x - left_w - 64.0, sz.y - 96.0)
	var hx := left_w + 46.0
	var hy := (sz.y - h_side) * 0.5 + 14.0
	_heat_rect = Rect2(Vector2(hx, hy), Vector2(h_side, h_side))

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(hx - 20.0, 24), "② 注意力权重矩阵 α = softmax(QKᵀ/√d_k)", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)
	var cell := h_side / float(n)
	for r in range(n):
		var row_p: PackedFloat64Array = _attn_weights[r]
		# Row label (Query)
		Palette.draw_text(_canvas, Palette.font_ui, Vector2(hx - 44.0, hy + (float(r) + 0.65) * cell), _tokens[r].left(2), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD if r == _query_idx else Palette.TEXT_MUTED)
		# Col label (Key)
		Palette.draw_text(_canvas, Palette.font_ui, Vector2(hx + float(r) * cell + 4.0, hy - 8.0), _tokens[r].left(2), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CYAN if r == _hover_key else Palette.TEXT_MUTED)
		for c in range(n):
			var w := float(row_p[c])
			var cr := Rect2(Vector2(hx + float(c) * cell, hy + float(r) * cell), Vector2(cell - 1.5, cell - 1.5))
			var col := Color(0.06, 0.09, 0.16, 1.0).lerp(Color("#00D8FF"), pow(clampf(w, 0.0, 1.0), 0.65))
			if w > 0.55:
				col = col.lerp(Palette.GOLD, (w - 0.55) * 1.4)
			_canvas.draw_rect(cr, col, true)
			if r == _query_idx:
				_canvas.draw_rect(cr, Palette.GOLD, false, 1.5)
			if cell >= 32.0:
				Palette.draw_text(_canvas, Palette.font_math, cr.position + Vector2(4.0, cell * 0.62), "%.2f" % w, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color(0.04, 0.06, 0.12, 1.0) if w > 0.52 else Palette.TEXT_MAIN)
