extends LabBase
## Lab 2.3: Variational Autoencoder (VAE) — Continuous 2D Latent Space,
## KL Weight beta Tradeoff (AE Dead Holes vs VAE Smooth Manifold vs Posterior Collapse),
## and Reparameterization Trick z = mu + sigma * eps.

var _latent_canvas: Control
var _decoder_canvas: Control
var _beta_slider: HSlider
var _beta_lbl: Label
var _class_opt: OptionButton
var _auto_btn: Button
var _stats_rtl: RichTextLabel
var _auto_demo: bool = false
var _auto_timer: float = 0.0

var _beta: float = 1.0
var _active_class: int = 0
var _z_sample: Vector2 = Vector2(-0.8, 0.7)
var _eps_sample: Vector2 = Vector2(0.45, -0.30)
var _dragging_z: bool = false
var _interp_tween: Tween = null
var _interp_idx: int = 0

var _rng := RandomNumberGenerator.new()

# 4 distinct procedural morphologies (radius, aspect, hollowness, lobulation, accent color)
const CLASSES: Array = [
	{"name": "① 圆形囊肿", "dir": Vector2(-1.0, 1.0), "col": Color("#38BDF8"), "aspect": 1.0, "hollow": 0.0, "lobes": 0.0},
	{"name": "② 椭圆病灶", "dir": Vector2(1.0, 1.0), "col": Color("#34D399"), "aspect": 1.75, "hollow": 0.0, "lobes": 0.0},
	{"name": "③ 环状空洞", "dir": Vector2(-1.0, -1.0), "col": Color("#FBBF24"), "aspect": 1.05, "hollow": 0.62, "lobes": 0.0},
	{"name": "④ 分叶结节", "dir": Vector2(1.0, -1.0), "col": Color("#FB7185"), "aspect": 1.15, "hollow": 0.12, "lobes": 0.34}
]


func get_lab_id() -> String:
	return "lab_08"


func get_lab_title() -> String:
	return "2.3 变分自编码器 VAE"


func _ready() -> void:
	_rng.seed = 2026
	_build_ui()
	_sample_from_active_class()


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left: Interactive 2D Latent Space (z1, z2) ---
	var lat_panel := PanelContainer.new()
	lat_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	lat_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	lat_panel.size_flags_stretch_ratio = 1.35
	lat_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.048, 0.066, 0.112, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	hbox.add_child(lat_panel)

	var lat_wrap := Control.new()
	lat_wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	lat_wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	lat_panel.add_child(lat_wrap)

	_latent_canvas = Control.new()
	_latent_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_latent_canvas.clip_contents = true
	_latent_canvas.mouse_filter = Control.MOUSE_FILTER_STOP
	_latent_canvas.draw.connect(_on_latent_draw)
	_latent_canvas.gui_input.connect(_on_latent_input)
	lat_wrap.add_child(_latent_canvas)

	var l_help := HelpBadge.new(
		"二维潜空间 (z₁, z₂) 交互说明",
		"在潜空间任意位置点击或拖动采样点 z，实时观察中间解码器的连续形态变化！",
		"[b][color=#38BDF8]什么是潜空间（Latent Space）？[/color][/b]\n编码器把高维图像压缩成一个低维坐标 z = (z₁, z₂)。\n• 绿色虚线同心圆是标准正态先验 [b]N(0, I)[/b]。\n• 4 个发光椭圆是不同形态被编码后的分布 q(z|x) = N(μ, σ²)。\n• 把 β 调成 0（普通自编码器）时，4 个孤岛彼此远离，点击中间黑色空洞会解码出失真噪点；调回 β=1（标准 VAE）后，KL 散度把 4 团云整齐拉拢，任意点击都能平滑插值生成新样本！"
	)
	l_help.anchor_left = 1.0
	l_help.anchor_right = 1.0
	l_help.offset_left = -28
	l_help.offset_right = -6
	l_help.offset_top = 6
	l_help.offset_bottom = 28
	lat_wrap.add_child(l_help)

	# --- Center: Live Decoded Morphology + Reparameterization Diagram ---
	var dec_panel := PanelContainer.new()
	dec_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	dec_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	dec_panel.size_flags_stretch_ratio = 0.88
	dec_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.048, 0.066, 0.112, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	hbox.add_child(dec_panel)

	var dec_wrap := Control.new()
	dec_wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	dec_wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	dec_panel.add_child(dec_wrap)

	_decoder_canvas = Control.new()
	_decoder_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_decoder_canvas.clip_contents = true
	_decoder_canvas.draw.connect(_on_decoder_draw)
	dec_wrap.add_child(_decoder_canvas)

	var d_help := HelpBadge.new(
		"解码器重建与死区噪声",
		"展示当前潜变量 z 经解码器 p(x|z) 生成的形态；若 z 落入 AE 空白死区会出现破碎噪声。",
		"在普通自编码器（β=0）中，解码器从未见过云团之外的坐标，因此从空白处采样会解码出破碎乱码。\n开启 KL 约束（β=1）后，整个原点附近都被训练样本的分布云覆盖，实现了真正的「从随机噪声生成逼真新图像」。"
	)
	d_help.anchor_left = 1.0
	d_help.anchor_right = 1.0
	d_help.offset_left = -28
	d_help.offset_right = -6
	d_help.offset_top = 6
	d_help.offset_bottom = 28
	dec_wrap.add_child(d_help)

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
		"KL 约束强度 β", Palette.GOLD,
		"ELBO 里的两大拔河力量",
		"β=0 退化为普通自编码器（空洞多）；β=1 平衡连续生成；β 过大导致后验坍缩。",
		"[b][color=#FBBF24]β 的三种状态对比[/color][/b]\n• [b]β = 0（普通 AE）[/b]：重建极准，但编码分布缩成孤立小点、互相远离，潜空间充满无法解码的死区。\n• [b]β = 1（标准 VAE）[/b]：KL 散度把所有云团拉回 N(0, I) 并适度撑宽，既保留类间区分又消除空洞。\n• [b]β ≥ 3.5（后验坍缩）[/b]：KL 惩罚压倒一切，所有类别全塌缩到原点 (0,0)，解码结果全糊成一团平均图！"
	))

	var b_hdr := Palette.make_param_header("KL 权重 β", Palette.GOLD)
	svb.add_child(b_hdr["row"])
	_beta_lbl = b_hdr["value_label"]

	_beta_slider = HSlider.new()
	_beta_slider.min_value = 0.0
	_beta_slider.max_value = 4.0
	_beta_slider.step = 0.05
	_beta_slider.value = _beta
	_beta_slider.value_changed.connect(func(v: float) -> void:
		_beta = v
		_update_all()
		pulse_symbol("beta", 0.75)
		pulse_symbol("kl", 0.75)
	)
	svb.add_child(_beta_slider)

	var preset_row := HBoxContainer.new()
	preset_row.add_theme_constant_override("separation", 4)
	svb.add_child(preset_row)
	for item in [["AE β=0", 0.0], ["VAE β=1", 1.0], ["坍缩 β=4", 4.0]]:
		var pb := Button.new()
		pb.text = str(item[0])
		pb.focus_mode = Control.FOCUS_NONE
		pb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		var bv: float = float(item[1])
		pb.pressed.connect(func() -> void: _beta_slider.value = bv)
		preset_row.add_child(pb)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_header(
		"重参数化采样", Palette.CYAN,
		"为什么需要重参数化技巧？",
		"直接从 N(μ, σ²) 抽样不可导；改写为 z = μ + σ ⊙ ε 后梯度可直通 μ 和 σ。",
		"[b][color=#38BDF8]反向传播的断桥与修桥[/color][/b]\n神经网络无法对“掷骰子”这个随机操作求导。\n\nVAE 的神来之笔是把随机性剥离到外部常数噪声 [b]ε ~ N(0, I)[/b]，再做确定性运算 [b]z = μ + σ ⊙ ε[/b]。这样随机节点变成旁路输入，梯度 ∂L/∂μ = ∂L/∂z 和 ∂L/∂σ = ∂L/∂z · ε 就能畅通回传！"
	))

	_class_opt = Palette.make_option_button()
	for i in range(CLASSES.size()):
		_class_opt.add_item(str(CLASSES[i]["name"]), i)
	_class_opt.select(0)
	_class_opt.item_selected.connect(func(idx: int) -> void:
		_active_class = idx
		_sample_from_active_class()
	)
	svb.add_child(_class_opt)

	var samp_btn := Button.new()
	samp_btn.text = "重新采样 ε ~ N(0, I)"
	samp_btn.focus_mode = Control.FOCUS_NONE
	samp_btn.pressed.connect(func() -> void:
		_sample_from_active_class()
		pulse_symbol("reparam", 0.85)
	)
	svb.add_child(samp_btn)

	var interp_row := HBoxContainer.new()
	interp_row.add_theme_constant_override("separation", 6)
	svb.add_child(interp_row)

	var interp_btn := Button.new()
	interp_btn.text = "单步插值"
	interp_btn.focus_mode = Control.FOCUS_NONE
	interp_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	interp_btn.pressed.connect(step_forward)
	interp_row.add_child(interp_btn)

	_auto_btn = Button.new()
	_auto_btn.text = "▶ 自动漫游"
	_auto_btn.toggle_mode = true
	_auto_btn.focus_mode = Control.FOCUS_NONE
	_auto_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_auto_btn.toggled.connect(func(v: bool) -> void:
		_auto_demo = v
		_auto_timer = 0.0
		_auto_btn.text = "⏸ 暂停" if v else "▶ 自动漫游"
		if v:
			step_forward()
	)
	interp_row.add_child(_auto_btn)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("ELBO 损失分解", Palette.CORAL))

	_stats_rtl = RichTextLabel.new()
	_stats_rtl.bbcode_enabled = true
	_stats_rtl.fit_content = true
	_stats_rtl.scroll_active = false
	_stats_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_stats_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_stats_rtl)


func _get_cluster_mu(cls_idx: int) -> Vector2:
	var base_dir: Vector2 = CLASSES[cls_idx]["dir"]
	# As beta increases from 0 -> 4, KL rubber band pulls cluster centers smoothly toward (0,0)!
	var dist := lerpf(2.35, 0.08, clampf(pow(_beta / 4.0, 0.58), 0.0, 1.0))
	return base_dir * (dist * 0.72)


func _get_cluster_sigma() -> float:
	# AE (beta=0) collapses to tiny pinpoint variance 0.14; VAE expands toward N(0,1) sigma=0.98
	return lerpf(0.14, 0.96, clampf(pow(_beta / 3.5, 0.52), 0.0, 1.0))


func _sample_from_active_class() -> void:
	_eps_sample = Vector2(clampf(_rng.randfn(0.0, 0.85), -1.8, 1.8), clampf(_rng.randfn(0.0, 0.85), -1.8, 1.8))
	var mu := _get_cluster_mu(_active_class)
	var sig := _get_cluster_sigma()
	_z_sample = mu + _eps_sample * sig
	_update_all()


func step_forward() -> void:
	_interp_idx = (_interp_idx + 1) % CLASSES.size()
	var target_mu := _get_cluster_mu(_interp_idx)
	var start_z := _z_sample
	if _interp_tween != null and _interp_tween.is_valid():
		_interp_tween.kill()
	_interp_tween = create_tween()
	_interp_tween.tween_method(func(t: float) -> void:
		_z_sample = start_z.lerp(target_mu, t)
		_update_all()
	, 0.0, 1.0, 0.95).set_trans(Tween.TRANS_CUBIC).set_ease(Tween.EASE_IN_OUT)
	pulse_symbol("reparam", 0.8)


func reset_lab() -> void:
	_auto_demo = false
	if _auto_btn != null:
		_auto_btn.set_pressed_no_signal(false)
		_auto_btn.text = "▶ 自动漫游"
	_beta = 1.0
	_beta_slider.set_value_no_signal(1.0)
	_active_class = 0
	_class_opt.select(0)
	_sample_from_active_class()


func _process(delta: float) -> void:
	if not _auto_demo:
		return
	_auto_timer += delta
	if _auto_timer >= 1.6:
		_auto_timer = 0.0
		step_forward()


func _compute_kl_gaussian(mu: Vector2, sig: float) -> float:
	# Exact analytical D_KL(N(mu, sig^2 I) || N(0, I)) in 2D
	var s2 := sig * sig
	return 0.5 * (mu.length_squared() + 2.0 * s2 - 2.0 - 2.0 * log(maxf(s2, 1e-6)))


func _compute_dead_hole_factor(z: Vector2) -> float:
	# Measures how far z sits outside ALL encoded Gaussian clouds (in sigma units)
	var sig := _get_cluster_sigma()
	var min_z_dist := 1e9
	for i in range(CLASSES.size()):
		var d := z.distance_to(_get_cluster_mu(i)) / maxf(sig, 0.08)
		min_z_dist = minf(min_z_dist, d)
	return clampf((min_z_dist - 2.1) / 3.5, 0.0, 1.0)


func _update_all() -> void:
	_beta_lbl.text = "%.2f" % _beta
	var mu := _get_cluster_mu(_active_class)
	var sig := _get_cluster_sigma()
	var kl := _compute_kl_gaussian(mu, sig)
	# Toy reconstruction error rises smoothly as classes overlap/collapse at high beta
	var recon := 0.04 + 0.58 * clampf(pow(_beta / 4.0, 1.4), 0.0, 1.0)
	var elbo_loss := recon + _beta * kl
	var hole := _compute_dead_hole_factor(_z_sample)

	var state_str := ""
	if _beta < 0.15:
		state_str = "[color=%s]状态：普通 AE（潜空间存在大量死区）[/color]" % Palette.HEX_CORAL
	elif _beta > 2.8:
		state_str = "[color=%s]状态：后验坍缩（重建模糊失真）[/color]" % Palette.HEX_GOLD
	else:
		state_str = "[color=%s]状态：健康 VAE（连续平滑可生成）[/color]" % Palette.HEX_EMERALD

	_stats_rtl.text = (
		"[color=%s]重建损失 L_rec:[/color] %.3f\n" +
		"[color=%s]KL 散度 D_KL:[/color] %.3f\n" +
		"[color=%s]总目标 L_ELBO:[/color] %.3f\n" +
		"[color=%s]当前点死区噪声:[/color] %d%%\n%s"
	) % [
		Palette.HEX_CYAN, recon,
		Palette.HEX_GOLD, kl,
		Palette.HEX_CORAL, elbo_loss,
		Palette.HEX_CORAL if hole > 0.25 else Palette.HEX_EMERALD, int(round(hole * 100.0)),
		state_str
	]

	emit_formula(
		"VAE 变分下界与重参数化 · ELBO",
		[
			{"key": "rec", "text": "L_ELBO = ‖x - x̂‖²", "color": Palette.HEX_CYAN},
			{"key": "", "text": " + ", "color": Palette.HEX_TEXT},
			{"key": "beta", "text": "β", "color": Palette.HEX_GOLD},
			{"key": "", "text": "·", "color": Palette.HEX_TEXT},
			{"key": "kl", "text": "D_KL(q(z|x) ‖ N(0,I))", "color": Palette.HEX_EMERALD},
			{"key": "", "text": "  |  ", "color": Palette.HEX_MUTED},
			{"key": "reparam", "text": "z = μ + σ ⊙ ε", "color": Palette.HEX_VIOLET}
		],
		"[color=%s]β=%.2f[/color]  [color=%s]L_rec=%.3f[/color]  [color=%s]D_KL=%.3f[/color]  [color=%s]z=(%+.2f, %+.2f)[/color]" % [
			Palette.HEX_GOLD, _beta, Palette.HEX_CYAN, recon, Palette.HEX_EMERALD, kl,
			Palette.HEX_VIOLET, _z_sample.x, _z_sample.y
		],
		"重建项保真、KL 项把潜空间拉向正态先验消除空洞；重参数化让梯度畅通。",
		"VAE 同时平衡「重建清晰度」与「潜空间规则性」，实现从任意随机采样生成连续样本。",
		"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [color=#38BDF8][b]‖x - x̂‖²[/b][/color]（重建损失）：要求解码器从 z 还原出的图像 x̂ 尽可能接近原图 x。\n• [color=#34D399][b]D_KL(q(z|x) ‖ N(0, I))[/b][/color]：强制编码分布 q(z|x) 贴近标准正态先验，避免各样本各自为政留下空白死区。\n• [color=#FBBF24][b]β[/b][/color]：两项之间的平衡权重（β-VAE 超参数）。\n• [color=#A78BFA][b]z = μ + σ ⊙ ε[/b][/color]（重参数化技巧）：ε ~ N(0, I) 是外部标准正态噪声，使梯度可以对 μ 和 σ 求导。"
	)

	_latent_canvas.queue_redraw()
	_decoder_canvas.queue_redraw()


func _lat_to_px(z: Vector2) -> Vector2:
	var sz := _latent_canvas.size
	var pad := 34.0
	var side := minf(sz.x - pad * 2.0, sz.y - pad * 2.0 - 18.0)
	var origin := Vector2((sz.x - side) * 0.5, pad + 16.0 + (sz.y - pad * 2.0 - 18.0 - side) * 0.5)
	var u := (z.x + 3.0) / 6.0
	var v := 1.0 - (z.y + 3.0) / 6.0
	return origin + Vector2(u * side, v * side)


func _px_to_lat(px: Vector2) -> Vector2:
	var sz := _latent_canvas.size
	var pad := 34.0
	var side := minf(sz.x - pad * 2.0, sz.y - pad * 2.0 - 18.0)
	var origin := Vector2((sz.x - side) * 0.5, pad + 16.0 + (sz.y - pad * 2.0 - 18.0 - side) * 0.5)
	var u := clampf((px.x - origin.x) / maxf(side, 1.0), 0.0, 1.0)
	var v := clampf((px.y - origin.y) / maxf(side, 1.0), 0.0, 1.0)
	return Vector2(lerpf(-3.0, 3.0, u), lerpf(3.0, -3.0, v))


func _on_latent_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		var mb: InputEventMouseButton = event
		if mb.button_index == MOUSE_BUTTON_LEFT:
			_dragging_z = mb.pressed
			if mb.pressed:
				_z_sample = _px_to_lat(mb.position)
				_update_all()
	elif event is InputEventMouseMotion and _dragging_z:
		_z_sample = _px_to_lat((event as InputEventMouseMotion).position)
		_update_all()


func _on_latent_draw() -> void:
	var sz := _latent_canvas.size
	if sz.x < 60.0 or sz.y < 60.0:
		return
	var pad := 34.0
	var side := minf(sz.x - pad * 2.0, sz.y - pad * 2.0 - 18.0)
	var scale_px := side / 6.0
	var center := _lat_to_px(Vector2.ZERO)

	Palette.draw_text(_latent_canvas, Palette.font_bold, Vector2(12, 22), "① 二维潜空间 (z₁, z₂) · 拖动任意采样点 z", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)

	# Axes
	_latent_canvas.draw_line(_lat_to_px(Vector2(-3.0, 0.0)), _lat_to_px(Vector2(3.0, 0.0)), Palette.AXIS_COLOR, 1.1)
	_latent_canvas.draw_line(_lat_to_px(Vector2(0.0, -3.0)), _lat_to_px(Vector2(0.0, 3.0)), Palette.AXIS_COLOR, 1.1)

	# Standard Normal Prior N(0, I) rings at 1-sigma and 2-sigma
	for r_sig: float in [1.0, 2.0]:
		_latent_canvas.draw_arc(center, r_sig * scale_px, 0.0, TAU, 64, Color(Palette.EMERALD.r, Palette.EMERALD.g, Palette.EMERALD.b, 0.35), 1.4, true)
	Palette.draw_text(_latent_canvas, Palette.font_math, center + Vector2(scale_px * 0.72, -scale_px * 0.72), "N(0, I)", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)

	# 4 Encoded Gaussian Clouds q(z|x_k)
	var sig := _get_cluster_sigma()
	for i in range(CLASSES.size()):
		var mu := _get_cluster_mu(i)
		var m_px := _lat_to_px(mu)
		var col: Color = CLASSES[i]["col"]
		_latent_canvas.draw_circle(m_px, sig * 1.8 * scale_px, Color(col.r, col.g, col.b, 0.10))
		_latent_canvas.draw_circle(m_px, sig * 1.1 * scale_px, Color(col.r, col.g, col.b, 0.22))
		_latent_canvas.draw_arc(m_px, sig * 1.3 * scale_px, 0.0, TAU, 36, Color(col.r, col.g, col.b, 0.78), 1.8, true)
		_latent_canvas.draw_circle(m_px, 4.0, col)
		Palette.draw_text(_latent_canvas, Palette.font_ui, m_px + Vector2(-28, -sig * 1.3 * scale_px - 6), str(CLASSES[i]["name"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, col)

	# Reparameterization vector for active class: mu -> z_sample
	var act_mu_px := _lat_to_px(_get_cluster_mu(_active_class))
	var z_px := _lat_to_px(_z_sample)
	if act_mu_px.distance_to(z_px) > 6.0:
		Palette.draw_glow_arrow(_latent_canvas, act_mu_px, z_px, Palette.GOLD, 1.8, 8.0)

	# Sampled cursor z
	Palette.draw_glow_dot(_latent_canvas, z_px, 7.5, Color.WHITE, Palette.GOLD)
	Palette.draw_text(_latent_canvas, Palette.font_math, z_px + Vector2(10, -6), "z=(%+.1f,%+.1f)" % [_z_sample.x, _z_sample.y], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)


func _on_decoder_draw() -> void:
	var sz := _decoder_canvas.size
	if sz.x < 60.0 or sz.y < 60.0:
		return

	Palette.draw_text(_decoder_canvas, Palette.font_bold, Vector2(12, 22), "② 解码器输出 x̂ = Decoder(z)", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.VIOLET)

	# Interpolate morphological parameters across the 4 encoded classes
	var weights := PackedFloat64Array()
	weights.resize(CLASSES.size())
	var w_sum := 0.0
	var temp := maxf(_get_cluster_sigma() * 1.6, 0.55)
	for i in range(CLASSES.size()):
		var d2 := _z_sample.distance_squared_to(_get_cluster_mu(i))
		var w := exp(-d2 / (2.0 * temp * temp))
		weights[i] = w
		w_sum += w

	var aspect := 0.0
	var hollow := 0.0
	var lobes := 0.0
	var col_mix := Color(0, 0, 0, 1)
	for i in range(CLASSES.size()):
		var wn := float(weights[i]) / maxf(w_sum, 1e-6)
		aspect += wn * float(CLASSES[i]["aspect"])
		hollow += wn * float(CLASSES[i]["hollow"])
		lobes += wn * float(CLASSES[i]["lobes"])
		var cc: Color = CLASSES[i]["col"]
		col_mix.r += wn * cc.r
		col_mix.g += wn * cc.g
		col_mix.b += wn * cc.b

	var hole := _compute_dead_hole_factor(_z_sample)
	var collapse := clampf((_beta - 2.6) / 1.4, 0.0, 1.0)
	var center := Vector2(sz.x * 0.5, sz.y * 0.44)
	var base_r := minf(sz.x, sz.y) * 0.24

	# Draw dark imaging viewport frame
	var box_s := base_r * 2.9
	var box_r := Rect2(center - Vector2(box_s * 0.5, box_s * 0.5), Vector2(box_s, box_s))
	_decoder_canvas.draw_rect(box_r, Color(0.025, 0.038, 0.068, 1.0), true)
	_decoder_canvas.draw_rect(box_r, Palette.CORAL if hole > 0.35 else Palette.PANEL_BORDER, false, 1.6)

	# Draw procedural decoded morphology contour
	var segs := 72
	var outer_pts := PackedVector2Array()
	for s in range(segs):
		var ang := float(s) / float(segs) * TAU
		var lobe_mod := 1.0 + lobes * cos(2.0 * ang)
		var noise_mod := 1.0 + hole * 0.42 * sin(13.0 * ang + _z_sample.x * 7.0) * cos(9.0 * ang - _z_sample.y * 5.0)
		var rx := base_r * aspect * 0.85 * lobe_mod * noise_mod
		var ry := base_r / sqrt(aspect) * 0.85 * lobe_mod * noise_mod
		outer_pts.append(center + Vector2(cos(ang) * rx, sin(ang) * ry))

	var fill_col := col_mix.lerp(Color(0.55, 0.58, 0.65, 1.0), collapse * 0.72)
	fill_col.a = lerpf(0.75, 0.30, collapse)
	_decoder_canvas.draw_colored_polygon(outer_pts, fill_col)
	outer_pts.append(outer_pts[0])
	Palette.draw_glow_polyline(_decoder_canvas, outer_pts, col_mix.lerp(Palette.CORAL, hole * 0.7), 2.4, 0.28)

	# Inner necrotic cavity if hollow > 0.08
	if hollow > 0.08 and collapse < 0.75:
		var inner_r := base_r * hollow * 0.78 * (1.0 - collapse * 0.5)
		_decoder_canvas.draw_circle(center, inner_r, Color(0.03, 0.045, 0.08, 0.92))
		_decoder_canvas.draw_arc(center, inner_r, 0.0, TAU, 36, Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.65), 1.4, true)

	# Dead-hole static speckles when sampling outside AE manifold
	if hole > 0.2:
		var dots := int(hole * 48.0)
		for k in range(dots):
			var sx := fmod(absf(sin(float(k) * 12.9898 + _z_sample.x * 3.1) * 43758.5453), 1.0)
			var sy := fmod(absf(cos(float(k) * 78.233 + _z_sample.y * 2.7) * 24634.6345), 1.0)
			var dp := box_r.position + Vector2(sx * box_s, sy * box_s)
			_decoder_canvas.draw_circle(dp, 2.2, Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, hole * 0.75))

	# Bottom caption inside decoder panel
	var cap_y := box_r.end.y + 22.0
	if hole > 0.35:
		Palette.draw_text(_decoder_canvas, Palette.font_bold, Vector2(14, cap_y), "⚠ 落入潜空间死区：解码失真！", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CORAL)
	elif collapse > 0.5:
		Palette.draw_text(_decoder_canvas, Palette.font_bold, Vector2(14, cap_y), "⚠ KL 过重（后验坍缩）：形态模糊平均化", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)
	else:
		Palette.draw_text(_decoder_canvas, Palette.font_bold, Vector2(14, cap_y), "✓ 连续平滑解码：可自由插值生成", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.EMERALD)

	Palette.draw_text(_decoder_canvas, Palette.font_math, Vector2(14, cap_y + 20.0), "z = μ + σ⊙ε = (%+.2f, %+.2f)" % [_z_sample.x, _z_sample.y], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.TEXT_MUTED)
