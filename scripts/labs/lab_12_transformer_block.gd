extends LabBase
## Lab 3.2: Transformer Block — Multi-Head Attention Subspace Specialization
## + Animated Pre-LN / Post-LN Block Dataflow (LN -> MHA -> +Residual -> LN -> FFN -> +Residual).

var _canvas: Control
var _head_opt: OptionButton
var _ln_opt: OptionButton
var _auto_btn: Button
var _info_rtl: RichTextLabel

var _active_head: int = 4   # 0..3 = specific head, 4 = All 4 heads fused!
var _pre_ln: bool = true
var _stage_idx: int = 0     # 0..5 animated highlight inside Transformer Block
var _auto_demo: bool = false
var _auto_timer: float = 0.0

const TOKENS: Array[String] = ["左肺", "上叶", "可见", "磨玻璃", "结节", "需", "随访"]

# 4 Specialized Heads: each stores [from_idx, to_idx, strength]
const HEADS: Array = [
	{
		"name": "Head 1 · 解剖定位",
		"col": Color("#38BDF8"),
		"desc": "专注将病灶「结节」锚定到「左肺」「上叶」解剖位置。",
		"links": [[4, 0, 0.92], [4, 1, 0.96], [1, 0, 0.85]]
	},
	{
		"name": "Head 2 · 影像征象",
		"col": Color("#FBBF24"),
		"desc": "专注把「磨玻璃」这一影像密度特征绑定到「结节」。",
		"links": [[4, 3, 0.98], [3, 2, 0.72], [2, 4, 0.68]]
	},
	{
		"name": "Head 3 · 临床决策",
		"col": Color("#34D399"),
		"desc": "跨越句中修饰，直接把「结节」连接到处理建议「需」「随访」。",
		"links": [[6, 4, 0.95], [5, 4, 0.82], [6, 5, 0.88]]
	},
	{
		"name": "Head 4 · 局部句法",
		"col": Color("#A78BFA"),
		"desc": "捕捉相邻词的局部短语结构与语法衔接。",
		"links": [[0, 1, 0.78], [1, 2, 0.72], [2, 3, 0.78], [3, 4, 0.80], [5, 6, 0.84]]
	}
]

const BLOCK_STAGES: Array[String] = [
	"输入词向量 X",
	"LayerNorm 稳定数值",
	"Multi-Head Attention 全局议事",
	"+ Residual 残差直通相加",
	"FFN (d→4d→d) 逐词深度琢磨",
	"+ Residual 输出至下一层"
]


func get_lab_id() -> String:
	return "lab_12"


func get_lab_title() -> String:
	return "3.2 Transformer Block · 多头与残差"


func _ready() -> void:
	_build_ui()
	_update_all()


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left: Multi-Head Visualizer + Transformer Block Pipeline ---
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
		"Transformer Block 四件套",
		"一个 Block 只做四件事：多头议事 (MHA)、独立琢磨 (FFN)、残差绕道 (+x)、层归一 (LN)。",
		"[b][color=#38BDF8]全现代大模型的通用积木[/color][/b]\n无论是 BERT、GPT-4、Llama、ViT 还是医学多模态大模型，本质都是把右侧这一个 Block 叠上 12~96 层：\n• [b]MHA（多头注意力）[/b]：让多个头分别关注解剖位置、影像征象、临床决策等不同语义关系，最后拼接融合。\n• [b]FFN（前馈网络）[/b]：每个词独自经过两层 MLP（先升维 4 倍再用 GELU/SwiGLU 过滤再降回），相当于给每个词做知识检索与消化。\n• [b]Residual + LayerNorm[/b]：无缝衔接 2.5 节，保证百层网络梯度畅通！"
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
		"多头视角切换", Palette.CYAN,
		"为什么要分成多个 Head？",
		"单头注意力容易把不同语义平均糊掉；多头把 d 维切成 H 份子空间并行各看各的！",
		"如果只有一个头，「结节」很难同时既连着「左肺上叶」（位置）、又连着「磨玻璃」（形态）、还连着「随访」（决策）。\n分成 H 个头（总维度 d_model = H × d_k，计算量几乎不变！）后，每个头专注一个语义子空间，最后 Concat 乘 W_O 汇总。"
	))

	_head_opt = Palette.make_option_button()
	for i in range(HEADS.size()):
		_head_opt.add_item(str(HEADS[i]["name"]), i)
	_head_opt.add_item("★ 四头并行融合 Concat", 4)
	_head_opt.select(4)
	_head_opt.item_selected.connect(func(idx: int) -> void:
		_active_head = idx
		pulse_symbol("mha", 0.8)
		_update_all()
	)
	svb.add_child(_head_opt)

	svb.add_child(Palette.make_section_header(
		"归一化位置", Palette.GOLD,
		"Pre-LN vs Post-LN",
		"现代 LLM（GPT/Llama/Qwen）全面采用 Pre-LN，因为残差主干彻底无阻拦、深层更稳。",
		"• [b]Post-LN（2017 原始论文）[/b]：LN(x + SubLayer(x))，残差主干被 LN 截断，深层需要极其精细的 Warmup。\n• [b]Pre-LN（现代标配）[/b]：x + SubLayer(LN(x))，恒等残差路径从第 1 层一路直通第 96 层，训练极其稳定！"
	))

	_ln_opt = Palette.make_option_button()
	_ln_opt.add_item("Pre-LN · 现代大模型标配", 0)
	_ln_opt.add_item("Post-LN · 2017 原始结构", 1)
	_ln_opt.select(0)
	_ln_opt.item_selected.connect(func(idx: int) -> void:
		_pre_ln = (idx == 0)
		pulse_symbol("ln", 0.8)
		_update_all()
	)
	svb.add_child(_ln_opt)

	svb.add_child(HSeparator.new())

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
	b_step.text = "推进信号流"
	b_step.focus_mode = Control.FOCUS_NONE
	b_step.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_step.pressed.connect(step_forward)
	btn_row.add_child(b_step)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("当前节点说明", Palette.VIOLET))

	_info_rtl = RichTextLabel.new()
	_info_rtl.bbcode_enabled = true
	_info_rtl.fit_content = true
	_info_rtl.scroll_active = false
	_info_rtl.add_theme_font_override("normal_font", Palette.font_ui)
	_info_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_info_rtl)


func step_forward() -> void:
	_stage_idx = (_stage_idx + 1) % BLOCK_STAGES.size()
	if _stage_idx == 2:
		_active_head = (_active_head + 1) % 5
		_head_opt.select(_active_head)
		pulse_symbol("mha", 0.8)
	elif _stage_idx == 4:
		pulse_symbol("ffn", 0.8)
	elif _stage_idx == 1:
		pulse_symbol("ln", 0.8)
	_update_all()


func reset_lab() -> void:
	_auto_demo = false
	if _auto_btn != null:
		_auto_btn.set_pressed_no_signal(false)
		_auto_btn.text = "▶ 自动演示"
	_active_head = 4
	_head_opt.select(4)
	_pre_ln = true
	_ln_opt.select(0)
	_stage_idx = 0
	_update_all()


func _process(delta: float) -> void:
	if not _auto_demo:
		return
	_auto_timer += delta
	if _auto_timer >= 1.35:
		_auto_timer = 0.0
		step_forward()


func _update_all() -> void:
	var h_desc := "四头并行拼接 Concat(h_1, …, h_4)·W_O：同时融合解剖定位、影像征象、临床决策与局部句法。"
	if _active_head < HEADS.size():
		h_desc = str(HEADS[_active_head]["name"]) + "：" + str(HEADS[_active_head]["desc"])

	_info_rtl.text = (
		"[b][color=%s]当前流经：%s[/color][/b]\n\n%s"
	) % [Palette.HEX_GOLD, BLOCK_STAGES[_stage_idx], h_desc]

	if _pre_ln:
		emit_formula(
			"Pre-LN Transformer Block",
			[
				{"key": "mha", "text": "x' = x + MHA(", "color": Palette.HEX_CYAN},
				{"key": "ln", "text": "LN(x)", "color": Palette.HEX_GOLD},
				{"key": "mha", "text": ")", "color": Palette.HEX_CYAN},
				{"key": "", "text": "   ;   ", "color": Palette.HEX_MUTED},
				{"key": "ffn", "text": "y = x' + FFN(", "color": Palette.HEX_VIOLET},
				{"key": "ln", "text": "LN(x')", "color": Palette.HEX_GOLD},
				{"key": "ffn", "text": ")", "color": Palette.HEX_VIOLET}
			],
			"[color=%s]MHA=Concat(head_1…head_H)·W_O[/color]  [color=%s]Mode=Pre-LN[/color]  [color=%s]Stage=%d/6[/color]" % [
				Palette.HEX_CYAN, Palette.HEX_EMERALD, Palette.HEX_GOLD, _stage_idx + 1
			],
			"Pre-LN 保持残差主干 x 无阻断直通，MHA 负责词间交互，FFN 负责逐词加工。",
			"现代大语言模型与视觉 Transformer 的标准单层残差块方程。",
			"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [color=#FBBF24][b]LN(·)[/b][/color]：LayerNorm（或 Llama 中的 RMSNorm），在进入子层前稳定数值尺度。\n• [color=#38BDF8][b]MHA[/b][/color]（Multi-Head Attention）：Concat(head_1, …, head_H)·W_O，跨 Token 汇总上下文信息。\n• [color=#A78BFA][b]FFN[/b][/color]（Position-wise Feed-Forward）：W_2·GELU(W_1·z + b_1) + b_2，对每个 Token 独立做高维非线性变换（常占总参数量的 2/3）。\n• [b]+ x / + x'[/b]：两条恒等残差高速公路，确保百层深度梯度稳定。"
		)
	else:
		emit_formula(
			"Post-LN Transformer Block (2017)",
			[
				{"key": "mha", "text": "x' = ", "color": Palette.HEX_TEXT},
				{"key": "ln", "text": "LN(", "color": Palette.HEX_GOLD},
				{"key": "mha", "text": "x + MHA(x)", "color": Palette.HEX_CYAN},
				{"key": "ln", "text": ")", "color": Palette.HEX_GOLD},
				{"key": "", "text": "   ;   ", "color": Palette.HEX_MUTED},
				{"key": "ln", "text": "y = LN(", "color": Palette.HEX_GOLD},
				{"key": "ffn", "text": "x' + FFN(x')", "color": Palette.HEX_VIOLET},
				{"key": "ln", "text": ")", "color": Palette.HEX_GOLD}
			],
			"[color=%s]MHA=Concat(head_1…head_H)·W_O[/color]  [color=%s]Mode=Post-LN[/color]  [color=%s]Stage=%d/6[/color]" % [
				Palette.HEX_CYAN, Palette.HEX_GOLD, Palette.HEX_GOLD, _stage_idx + 1
			],
			"Post-LN 将 LayerNorm 放在残差相加之后，深层训练时更依赖学习率 Warmup。",
			"2017 原始 Attention Is All You Need 论文中的残差归一排布。",
			"对比 Pre-LN 与 Post-LN：Post-LN 的 LN 位于残差主干路上，深层反向传播梯度易在浅层偏大或不稳定；现代大模型（GPT-3/Llama/Qwen）已普遍切换为 Pre-LN。"
		)
	_canvas.queue_redraw()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 120.0 or sz.y < 120.0:
		return

	var split_x := sz.x * 0.57

	# --- Left Side: Multi-Head Semantic Arcs ---
	var h_title := "① 多头注意力语义分工（四头并行融合）" if _active_head == 4 else ("① " + str(HEADS[_active_head]["name"]))
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16, 24), h_title, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN)

	var n := TOKENS.size()
	var pad_x := 18.0
	var uw := split_x - pad_x * 2.0
	var cw := minf((uw - float(n - 1) * 6.0) / float(n), 68.0)
	var gap := (uw - cw * float(n)) / float(maxi(n - 1, 1))
	var cy := sz.y * 0.68

	var centers: Array[Vector2] = []
	for i in range(n):
		var rx := pad_x + float(i) * (cw + gap)
		centers.append(Vector2(rx + cw * 0.5, cy))

	# Draw arcs for active head(s)
	var heads_to_draw: Array = [0, 1, 2, 3] if _active_head == 4 else [_active_head]
	for h_idx_v in heads_to_draw:
		var h_idx: int = int(h_idx_v)
		var hd: Dictionary = HEADS[h_idx]
		var col: Color = hd["col"]
		var links: Array = hd["links"]
		for lk in links:
			var a: int = int(lk[0])
			var b: int = int(lk[1])
			var str_v: float = float(lk[2])
			var p0 := centers[a]
			var p1 := centers[b]
			var arch := 40.0 + absf(p1.x - p0.x) * 0.42 + float(h_idx) * 14.0
			var pts := PackedVector2Array()
			for s in range(21):
				var t := float(s) / 20.0
				pts.append(Vector2(lerpf(p0.x, p1.x, t), cy - sin(t * PI) * arch))
			var alpha := 0.85 if _active_head != 4 else 0.72
			Palette.draw_glow_polyline(_canvas, pts, Color(col.r, col.g, col.b, alpha), 1.8 + str_v * 2.4, 0.28)

	# Draw Token boxes
	for i in range(n):
		var rx := pad_x + float(i) * (cw + gap)
		var r := Rect2(Vector2(rx, cy), Vector2(cw, 34.0))
		_canvas.draw_rect(r, Color(0.09, 0.14, 0.24, 0.96), true)
		_canvas.draw_rect(r, Palette.CYAN, false, 1.4)
		Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(6.0, 22.0), TOKENS[i], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)

	# Head color legend below tokens
	var ly := cy + 56.0
	for h_idx in range(HEADS.size()):
		var hd: Dictionary = HEADS[h_idx]
		var col: Color = hd["col"]
		var active := (_active_head == 4 or _active_head == h_idx)
		var lx := pad_x + float(h_idx % 2) * (uw * 0.50)
		var row_y := ly + float(h_idx / 2) * 22.0
		_canvas.draw_circle(Vector2(lx + 6, row_y - 4), 5.0, col if active else Color(col.r, col.g, col.b, 0.25))
		Palette.draw_text(_canvas, Palette.font_ui, Vector2(lx + 16, row_y), str(hd["name"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 12, col if active else Palette.TEXT_DIM)

	# Divider
	_canvas.draw_line(Vector2(split_x + 4, 16), Vector2(split_x + 4, sz.y - 16), Palette.PANEL_BORDER, 1.2)

	# --- Right Side: Vertical Transformer Block Dataflow Diagram ---
	var rx0 := split_x + 22.0
	var rw := sz.x - rx0 - 18.0
	var cx := rx0 + rw * 0.52
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx0, 24), "② 单个 Block 数据流 (%s)" % ("Pre-LN" if _pre_ln else "Post-LN"), HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)

	var bw := minf(rw * 0.64, 196.0)
	var bh := 34.0
	var ys: Array[float] = [
		sz.y - 44.0,          # 0: Input X
		sz.y - 104.0,         # 1: LN / MHA
		sz.y - 164.0,         # 2: MHA / +Res
		sz.y - 224.0,         # 3: +Res / LN
		sz.y - 284.0,         # 4: FFN
		sz.y - 344.0          # 5: +Res Output
	]
	var labels := [
		"输入 X (N × d)",
		"LayerNorm" if _pre_ln else "Multi-Head Attn",
		"Multi-Head Attn" if _pre_ln else "+ Residual (x)",
		"+ Residual (x)" if _pre_ln else "LayerNorm",
		"FFN (d→4d→d)",
		"+ Residual → 输出" if _pre_ln else "LN(x'+FFN) → 输出"
	]
	var cols: Array[Color] = [
		Palette.TEXT_MAIN,
		Palette.GOLD if _pre_ln else Palette.CYAN,
		Palette.CYAN if _pre_ln else Palette.EMERALD,
		Palette.EMERALD if _pre_ln else Palette.GOLD,
		Palette.VIOLET,
		Palette.EMERALD
	]

	# Main vertical arrows
	for i in range(5):
		Palette.draw_glow_arrow(_canvas, Vector2(cx, ys[i] - bh * 0.5), Vector2(cx, ys[i + 1] + bh * 0.5), Palette.AXIS_COLOR, 1.8, 7.0)

	# Residual skip bypass curves on left of blocks!
	var skip_x := cx - bw * 0.5 - 24.0
	var r1_from := ys[0] - 8.0
	var r1_to := ys[3] if _pre_ln else ys[2]
	var r1_pts := PackedVector2Array([Vector2(cx - bw * 0.5, r1_from), Vector2(skip_x, r1_from), Vector2(skip_x, r1_to), Vector2(cx - bw * 0.5, r1_to)])
	Palette.draw_glow_polyline(_canvas, r1_pts, Palette.EMERALD, 2.2, 0.28)

	var r2_from := r1_to - 12.0
	var r2_to := ys[5]
	var r2_pts := PackedVector2Array([Vector2(cx - bw * 0.5, r2_from), Vector2(skip_x, r2_from), Vector2(skip_x, r2_to), Vector2(cx - bw * 0.5, r2_to)])
	Palette.draw_glow_polyline(_canvas, r2_pts, Palette.EMERALD, 2.2, 0.28)

	# Block boxes
	for i in range(6):
		var is_cur := (i == _stage_idx)
		var col := cols[i]
		var r := Rect2(Vector2(cx - bw * 0.5, ys[i] - bh * 0.5), Vector2(bw, bh))
		var bg := Color(col.r, col.g, col.b, 0.30) if is_cur else Color(0.08, 0.11, 0.19, 0.94)
		_canvas.draw_rect(r, bg, true)
		_canvas.draw_rect(r, col, false, 2.4 if is_cur else 1.2)
		Palette.draw_text(_canvas, Palette.font_bold if is_cur else Palette.font_math, r.position + Vector2(12.0, 22.0), labels[i], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE if is_cur else col)
