extends LabBase
## Lab 3.3: Positional Encoding — RoPE (Rotary Position Embedding) 2D Multi-Frequency Clocks
## proving exact relative-distance shift invariance (R_m q)^T (R_n k) = q^T R_{n-m} k,
## plus Classic Sinusoidal Positional Encoding heatmap & decay curve.

enum Mode { ROPE, SINUSOIDAL }

var _canvas: Control
var _mode_opt: OptionButton
var _m_slider: HSlider
var _m_lbl: Label
var _n_slider: HSlider
var _n_lbl: Label
var _shift_slider: HSlider
var _shift_lbl: Label
var _rope_box: VBoxContainer
var _sin_box: VBoxContainer
var _auto_btn: Button
var _stats_rtl: RichTextLabel

var _mode: int = Mode.ROPE
var _pos_m: int = 2
var _pos_n: int = 5
var _shift_delta: float = 0.0
var _sin_ref_pos: int = 4
var _auto_demo: bool = false
var _auto_t: float = 0.0

# 3 frequency bands (fast second-hand, mid minute-hand, slow hour-hand)
const FREQS: Array[float] = [0.75, 0.28, 0.09]
const FREQ_NAMES: Array[String] = ["高频 θ₀=0.75 (局部近邻)", "中频 θ₁=0.28 (短语跨度)", "低频 θ₂=0.09 (长程篇章)"]


func get_lab_id() -> String:
	return "lab_13"


func get_lab_title() -> String:
	return "3.3 位置编码 · 正弦编码与 RoPE"


func _ready() -> void:
	_build_ui()
	_update_all()


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left: RoPE Clocks / Sinusoidal Wave Canvas ---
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
	_canvas.draw.connect(_on_canvas_draw)
	wrap.add_child(_canvas)

	var c_help := HelpBadge.new(
		"为什么 Transformer 必须加位置编码？",
		"自注意力只做集合内点积，没有顺序概念；RoPE 用二维旋转把相对距离直接写进内积！",
		"[b][color=#38BDF8]没有位置编码的后果[/color][/b]\n「患者有肿瘤，无转移」与「无肿瘤，有转移」在纯自注意力眼里词袋完全一样！\n\n[b][color=#FBBF24]RoPE 的惊艳之处（Llama / Qwen / DeepSeek 标配）[/color][/b]\n把 d 维向量两两配对成 d/2 个二维表盘，第 m 个词旋转 m·θ 角度。\n拖动右侧的「整体平移 Δ」或点「▶ 自动演示」：金色指针与青色指针一起绕表盘转动，但[b]两者之间的夹角 (n-m)·θ 与点积数值纹丝不动[/b]！这证明 RoPE 天然只依赖相对距离 (n-m)，且天然具备长程衰减特性。"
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
		"位置编码范式", Palette.CYAN,
		"绝对位置编码 vs 旋转位置编码",
		"对比 2017 正弦绝对编码与现代主流 RoPE 旋转位置编码。",
		"• [b]RoPE（现代大模型标配）[/b]：通过乘以旋转矩阵 R_m 将位置注入 Q 和 K，内积精确退化为只与相对距离 (n-m) 相关的函数，外推长上下文极强。\n• [b]正弦位置编码（2017 原始）[/b]：把不同频率的正弦/余弦波直接加到词向量上，像二进制钟表一样给每个位置打唯一指纹。"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① RoPE 旋转位置编码", Mode.ROPE)
	_mode_opt.add_item("② 正弦绝对位置编码", Mode.SINUSOIDAL)
	_mode_opt.select(Mode.ROPE)
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_mode = idx
		_rope_box.visible = (idx == Mode.ROPE)
		_sin_box.visible = (idx == Mode.SINUSOIDAL)
		_update_all()
	)
	svb.add_child(_mode_opt)

	svb.add_child(HSeparator.new())

	# RoPE controls
	_rope_box = VBoxContainer.new()
	_rope_box.add_theme_constant_override("separation", 6)
	svb.add_child(_rope_box)

	var m_hdr := Palette.make_param_header("Query 位置 m", Palette.GOLD)
	_rope_box.add_child(m_hdr["row"])
	_m_lbl = m_hdr["value_label"]
	_m_slider = HSlider.new()
	_m_slider.min_value = 0
	_m_slider.max_value = 12
	_m_slider.step = 1
	_m_slider.value = _pos_m
	_m_slider.value_changed.connect(func(v: float) -> void:
		_pos_m = int(v)
		pulse_symbol("rel", 0.65)
		_update_all()
	)
	_rope_box.add_child(_m_slider)

	var n_hdr := Palette.make_param_header("Key 位置 n", Palette.CYAN)
	_rope_box.add_child(n_hdr["row"])
	_n_lbl = n_hdr["value_label"]
	_n_slider = HSlider.new()
	_n_slider.min_value = 0
	_n_slider.max_value = 12
	_n_slider.step = 1
	_n_slider.value = _pos_n
	_n_slider.value_changed.connect(func(v: float) -> void:
		_pos_n = int(v)
		pulse_symbol("rel", 0.65)
		_update_all()
	)
	_rope_box.add_child(_n_slider)

	var sh_hdr := Palette.make_param_header(
		"整体平移 Δ", Palette.EMERALD,
		"验证平移不变性！",
		"同时把 m 和 n 往后平移 Δ 位：两根指针同步旋转，但夹角和点积严格不变！",
		"无论「青霉素…阿莫西林」出现在病历第 2~5 词，还是出现在第 202~205 词，只要它们的相对间距 (n - m) = 3 不变，RoPE 算出来的注意力打分就一模一样！"
	)
	_rope_box.add_child(sh_hdr["row"])
	_shift_lbl = sh_hdr["value_label"]
	_shift_slider = HSlider.new()
	_shift_slider.min_value = 0.0
	_shift_slider.max_value = 16.0
	_shift_slider.step = 0.1
	_shift_slider.value = 0.0
	_shift_slider.value_changed.connect(func(v: float) -> void:
		_shift_delta = v
		pulse_symbol("rot", 0.55)
		_update_all()
	)
	_rope_box.add_child(_shift_slider)

	# Sinusoidal controls
	_sin_box = VBoxContainer.new()
	_sin_box.visible = false
	_sin_box.add_theme_constant_override("separation", 6)
	svb.add_child(_sin_box)
	_sin_box.add_child(Palette.make_hint_label("展示位置 pos ∈ [0..23] × 维度 i ∈ [0..15] 的正余弦频率条纹图，以及相对距离余弦衰减。"))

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
		_auto_btn.text = "⏸ 暂停" if v else "▶ 自动演示"
	)
	btn_row.add_child(_auto_btn)

	var b_step := Button.new()
	b_step.text = "换间距"
	b_step.focus_mode = Control.FOCUS_NONE
	b_step.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_step.pressed.connect(step_forward)
	btn_row.add_child(b_step)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("实时旋转内积验证", Palette.GOLD))

	_stats_rtl = RichTextLabel.new()
	_stats_rtl.bbcode_enabled = true
	_stats_rtl.fit_content = true
	_stats_rtl.scroll_active = false
	_stats_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_stats_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_stats_rtl)


func _compute_rope_dot(m_pos: float, n_pos: float) -> float:
	# Unit base vectors q=(1,0), k=(1,0) across 3 2D frequency pairs -> sum cos((n-m)*theta_i)/3
	var s := 0.0
	for th in FREQS:
		var qv := Vector2(cos(m_pos * th), sin(m_pos * th))
		var kv := Vector2(cos(n_pos * th), sin(n_pos * th))
		s += qv.dot(kv)
	return s / float(FREQS.size())


func step_forward() -> void:
	if _mode == Mode.ROPE:
		_pos_n = (_pos_n + 2) % 13
		_n_slider.set_value_no_signal(_pos_n)
		pulse_symbol("rel", 0.75)
	else:
		_sin_ref_pos = (_sin_ref_pos + 3) % 20
	_update_all()


func reset_lab() -> void:
	_auto_demo = false
	if _auto_btn != null:
		_auto_btn.set_pressed_no_signal(false)
		_auto_btn.text = "▶ 自动演示"
	_pos_m = 2
	_pos_n = 5
	_shift_delta = 0.0
	_m_slider.set_value_no_signal(2)
	_n_slider.set_value_no_signal(5)
	_shift_slider.set_value_no_signal(0.0)
	_update_all()


func _process(delta: float) -> void:
	if not _auto_demo:
		return
	_auto_t += delta
	if _mode == Mode.ROPE:
		_shift_delta = fmod(_shift_delta + delta * 1.8, 16.0)
		_shift_slider.set_value_no_signal(_shift_delta)
		_update_all()
	else:
		if _auto_t >= 0.45:
			_auto_t = 0.0
			_sin_ref_pos = (_sin_ref_pos + 1) % 20
			_update_all()


func _update_all() -> void:
	var eff_m := float(_pos_m) + _shift_delta
	var eff_n := float(_pos_n) + _shift_delta
	var rel_d := _pos_n - _pos_m
	var dot_val := _compute_rope_dot(eff_m, eff_n)

	_m_lbl.text = "m = %d" % _pos_m
	_n_lbl.text = "n = %d" % _pos_n
	_shift_lbl.text = "+%.1f" % _shift_delta

	if _mode == Mode.ROPE:
		_stats_rtl.text = (
			"[color=%s]绝对位置:[/color] m=%.1f, n=%.1f\n" +
			"[color=%s]相对间距 (n-m):[/color] %+d\n" +
			"[color=%s]旋转后点积 (R_m q)ᵀ(R_n k):[/color] [b]%+.4f[/b]\n" +
			"[color=%s]✓ 平移 Δ 改变时点积严格恒定！[/color]"
		) % [
			Palette.HEX_TEXT, eff_m, eff_n,
			Palette.HEX_EMERALD, rel_d,
			Palette.HEX_GOLD, dot_val,
			Palette.HEX_EMERALD
		]
		emit_formula(
			"旋转位置编码 · RoPE",
			[
				{"key": "rot", "text": "(R_m q)ᵀ (R_n k)", "color": Palette.HEX_GOLD},
				{"key": "", "text": " = qᵀ ", "color": Palette.HEX_TEXT},
				{"key": "rel", "text": "R_{n-m}", "color": Palette.HEX_EMERALD},
				{"key": "", "text": " k   ,   θ_i = 10000^(-2i/d)", "color": Palette.HEX_CYAN}
			],
			"[color=%s]m=%.1f n=%.1f[/color]  [color=%s]n-m=%+d[/color]  [color=%s]dot=%+.4f[/color]" % [
				Palette.HEX_TEXT, eff_m, eff_n, Palette.HEX_EMERALD, rel_d, Palette.HEX_GOLD, dot_val
			],
			"给 Q、K 乘二维旋转矩阵 R_m / R_n，内积自然只取决于相对距离 (n - m)。",
			"以多频率时钟旋转代替加法编码，是 Llama / Qwen / DeepSeek 的统一位置方案。",
			"[b][color=#FBBF24]一、逐符号拆解[/color][/b]\n• [color=#FBBF24][b]R_m[/b][/color]：2×2 旋转矩阵，将向量逆时针旋转 m·θ 弧度。\n• [color=#34D399][b]R_{n-m} = R_mᵀ R_n[/b][/color]：旋转矩阵正交性质，绝对平移量 Δ 在相减中彻底消去！\n• [color=#38BDF8][b]θ_i = 10000^(-2i/d)[/b][/color]：不同维度对采用不同转速（高频分辨近邻词，低频分辨远距离段落）。"
		)
	else:
		_stats_rtl.text = (
			"[color=%s]参考位置 pos_ref:[/color] %d\n" +
			"[color=%s]左侧维:[/color] 高频快变（细粒度位置）\n" +
			"[color=%s]右侧维:[/color] 低频慢变（全局位置）"
		) % [Palette.HEX_GOLD, _sin_ref_pos, Palette.HEX_CYAN, Palette.HEX_VIOLET]
		emit_formula(
			"正弦绝对位置编码 · Sinusoidal PE",
			[
				{"key": "rot", "text": "PE(pos, 2i) = sin(pos / 10000^(2i/d))", "color": Palette.HEX_CYAN},
				{"key": "", "text": "  ;  ", "color": Palette.HEX_MUTED},
				{"key": "rel", "text": "PE(pos, 2i+1) = cos(…)", "color": Palette.HEX_VIOLET}
			],
			"[color=%s]pos_ref=%d[/color]  [color=%s]x_in = Emb(tok) + PE(pos)[/color]" % [
				Palette.HEX_GOLD, _sin_ref_pos, Palette.HEX_EMERALD
			],
			"将多频率正余弦波形直接加到词嵌入中，赋予每个位置独一无二的频率指纹。",
			"2017 原始 Transformer 论文提出的免学习位置编码。",
			"每个位置 pos 对应一行由不同波长正/余弦组成的向量；左侧维度像秒针高速振荡，右侧维度像时针缓慢变化，利用三角和差公式可线性表示相对位移。"
		)
	_canvas.queue_redraw()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 120.0 or sz.y < 120.0:
		return

	if _mode == Mode.ROPE:
		_draw_rope(sz)
	else:
		_draw_sinusoidal(sz)


func _draw_rope(sz: Vector2) -> void:
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16, 24), "① RoPE 多频率二维旋转钟表（拖动平移 Δ 观察绿色相对夹角纹丝不动！）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)

	var eff_m := float(_pos_m) + _shift_delta
	var eff_n := float(_pos_n) + _shift_delta
	var clock_y := sz.y * 0.34
	var clock_r := minf(sz.x * 0.125, sz.y * 0.21)

	for idx in range(FREQS.size()):
		var th := FREQS[idx]
		var cx := sz.x * (0.20 + float(idx) * 0.30)
		var center := Vector2(cx, clock_y)

		# Clock dial background & ticks
		_canvas.draw_circle(center, clock_r, Color(0.06, 0.09, 0.16, 0.92))
		_canvas.draw_arc(center, clock_r, 0.0, TAU, 48, Palette.PANEL_BORDER, 1.5, true)
		_canvas.draw_line(center - Vector2(clock_r, 0), center + Vector2(clock_r, 0), Palette.GRID_DIM, 1.0)
		_canvas.draw_line(center - Vector2(0, clock_r), center + Vector2(0, clock_r), Palette.GRID_DIM, 1.0)

		var ang_m := -eff_m * th
		var ang_n := -eff_n * th

		# Shaded emerald sector for relative angle (n - m) * th
		var sector := PackedVector2Array([center])
		for s in range(19):
			var a := lerpf(ang_m, ang_n, float(s) / 18.0)
			sector.append(center + Vector2(cos(a), sin(a)) * (clock_r * 0.56))
		_canvas.draw_colored_polygon(sector, Color(Palette.EMERALD.r, Palette.EMERALD.g, Palette.EMERALD.b, 0.24))

		var tip_m := center + Vector2(cos(ang_m), sin(ang_m)) * (clock_r * 0.88)
		var tip_n := center + Vector2(cos(ang_n), sin(ang_n)) * (clock_r * 0.88)
		Palette.draw_glow_arrow(_canvas, center, tip_m, Palette.GOLD, 2.4, 8.0)
		Palette.draw_glow_arrow(_canvas, center, tip_n, Palette.CYAN, 2.4, 8.0)
		_canvas.draw_circle(center, 4.0, Color.WHITE)

		Palette.draw_text(_canvas, Palette.font_bold, Vector2(cx - clock_r * 0.92, clock_y - clock_r - 12.0), FREQ_NAMES[idx], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MAIN)
		var sub_dot := cos(float(_pos_n - _pos_m) * th)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(cx - 46.0, clock_y + clock_r + 18.0), "cos(Δθ)=%+.2f" % sub_dot, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)

	# Bottom Zone: Relative Distance Decay Curve (d = n - m from 0 .. 16)
	var div_y := sz.y * 0.62
	_canvas.draw_line(Vector2(16, div_y), Vector2(sz.x - 16, div_y), Palette.PANEL_BORDER, 1.2)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16, div_y + 20), "② RoPE 相对距离衰减曲线（多频率叠加：越远衰减越明显，且与绝对位置无关）", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)

	var pl := 50.0
	var pr := sz.x - 32.0
	var pt := div_y + 34.0
	var pb := sz.y - 24.0
	var pw := pr - pl
	var ph := maxf(pb - pt, 40.0)
	var y_zero := pt + ph * 0.58

	_canvas.draw_line(Vector2(pl, y_zero), Vector2(pr, y_zero), Palette.AXIS_COLOR, 1.1)
	_canvas.draw_line(Vector2(pl, pt), Vector2(pl, pb), Palette.AXIS_COLOR, 1.1)

	var pts := PackedVector2Array()
	for s in range(96):
		var d_val := lerpf(0.0, 14.0, float(s) / 95.0)
		var dv := _compute_rope_dot(0.0, d_val)
		var px := pl + (d_val / 14.0) * pw
		var py := y_zero - dv * (ph * 0.48)
		pts.append(Vector2(px, py))
	Palette.draw_glow_polyline(_canvas, pts, Palette.CYAN, 2.4, 0.28)

	# Current relative distance marker
	var cur_d := absf(float(_pos_n - _pos_m))
	var cur_v := _compute_rope_dot(0.0, cur_d)
	var mx := pl + clampf(cur_d / 14.0, 0.0, 1.0) * pw
	var my := y_zero - cur_v * (ph * 0.48)
	Palette.draw_glow_dot(_canvas, Vector2(mx, my), 6.5, Palette.GOLD, Color.WHITE)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(mx + 10, my - 4), "|n-m|=%d → %+.2f" % [int(cur_d), cur_v], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)


func _draw_sinusoidal(sz: Vector2) -> void:
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16, 24), "正弦位置编码矩阵 PE(pos, dim) · 高频到低频指纹", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)
	var rows := 20
	var cols := 16
	var pad_l := 54.0
	var pad_t := 46.0
	var w := sz.x - pad_l - 28.0
	var h := sz.y - pad_t - 34.0
	var cw := w / float(cols)
	var ch := h / float(rows)

	for p in range(rows):
		Palette.draw_text(_canvas, Palette.font_math, Vector2(12, pad_t + (float(p) + 0.72) * ch), "p=%2d" % p, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD if p == _sin_ref_pos else Palette.TEXT_DIM)
		for d in range(cols):
			var freq := 1.0 / pow(1000.0, float(d / 2) * 2.0 / float(cols))
			var val := sin(float(p) * freq) if (d % 2 == 0) else cos(float(p) * freq)
			var col := Color(0.10, 0.14, 0.24, 1.0)
			if val >= 0.0:
				col = col.lerp(Palette.CYAN, val)
			else:
				col = col.lerp(Palette.CORAL, -val)
			var r := Rect2(Vector2(pad_l + float(d) * cw, pad_t + float(p) * ch), Vector2(cw - 1.0, ch - 1.0))
			_canvas.draw_rect(r, col, true)
		if p == _sin_ref_pos:
			_canvas.draw_rect(Rect2(Vector2(pad_l, pad_t + float(p) * ch), Vector2(w, ch)), Palette.GOLD, false, 2.0)

	Palette.draw_text(_canvas, Palette.font_ui, Vector2(pad_l, sz.y - 12), "← 高频维度（短距离快速变化）", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CYAN)
	Palette.draw_text(_canvas, Palette.font_ui, Vector2(pad_l + w - 180, sz.y - 12), "低频维度（长距离缓慢变化） →", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.VIOLET)
