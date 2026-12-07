extends LabBase
## Lab 3.4: Pretraining Paradigms — BERT (Bidirectional Encoder MLM)
## vs GPT (Causal Decoder Autoregressive LM) vs T5 (Encoder-Decoder Cross-Attention).

enum Paradigm { BERT, GPT, T5 }

var _canvas: Control
var _mode_opt: OptionButton
var _auto_btn: Button
var _info_rtl: RichTextLabel

var _paradigm: int = Paradigm.GPT
var _bert_mask_idx: int = 4     # Masked token in BERT ("结节")
var _gpt_step: int = 4          # Currently generating token index in GPT (1..N-1)
var _t5_step: int = 2           # Currently generating target token in T5 (0..3)
var _auto_demo: bool = false
var _auto_timer: float = 0.0

const SRC_TOKENS: Array[String] = ["胸部", "CT", "提示", "右肺", "结节", "建议", "复查"]
const TGT_TOKENS: Array[String] = ["[BOS]", "右肺", "结节", "需随访"]


func get_lab_id() -> String:
	return "lab_14"


func get_lab_title() -> String:
	return "3.4 预训练范式 · BERT / GPT / T5"


func _ready() -> void:
	_build_ui()
	_update_all()


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left: Mask Matrix + Generative/MLM Flow Stage ---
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
		"同一套 Transformer 衍生出三大流派",
		"本质区别只在「注意力掩码矩阵 M」：谁能看见谁，决定了模型擅长理解还是生成！",
		"[b][color=#38BDF8]三大路线一句话总结[/color][/b]\n• [color=#34D399][b]BERT（Encoder-only）[/b][/color]：全可见双向掩码，做「完形填空」——极擅长文本分类、医学实体抽取与向量检索。\n• [color=#38BDF8][b]GPT（Decoder-only）[/b][/color]：下三角因果掩码（右上角全填 -∞ 禁止偷看未来），逐词预测下一个 Token——统一了当今所有大语言模型（GPT/Claude/Llama/Qwen）！\n• [color=#A78BFA][b]T5 / BART（Encoder-Decoder）[/b][/color]：编码器双向读懂原文 + Cross-Attention 喂给因果解码器生成摘要或翻译。"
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
		"预训练架构范式", Palette.CYAN,
		"因果掩码 -∞ 的数学作用",
		"在 Softmax 前把未来位置加上 -∞，exp(-∞) = 0，从而彻底阻断未来信息泄露！",
		"训练 GPT 时，整句话并行送进 GPU 一次性算完所有位置的预测；靠下三角掩码 M（上三角为 -∞），保证第 t 步绝对看不到第 t+1 步的答案，兼得「训练高并行」与「推理自回归」。"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① GPT · 因果解码器 (Causal LM)", Paradigm.GPT)
	_mode_opt.add_item("② BERT · 双向编码器 (MLM)", Paradigm.BERT)
	_mode_opt.add_item("③ T5 · 编解码跨注意力 (Seq2Seq)", Paradigm.T5)
	_mode_opt.select(0)
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_paradigm = [Paradigm.GPT, Paradigm.BERT, Paradigm.T5][idx]
		pulse_symbol("mask", 0.85)
		_update_all()
	)
	svb.add_child(_mode_opt)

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
	b_step.text = "推进下一步"
	b_step.focus_mode = Control.FOCUS_NONE
	b_step.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b_step.pressed.connect(step_forward)
	btn_row.add_child(b_step)

	var b_cycle := Button.new()
	b_cycle.text = "切换三范式对比"
	b_cycle.focus_mode = Control.FOCUS_NONE
	b_cycle.pressed.connect(func() -> void:
		var next_opt := (_mode_opt.selected + 1) % 3
		_mode_opt.select(next_opt)
		_paradigm = [Paradigm.GPT, Paradigm.BERT, Paradigm.T5][next_opt]
		pulse_symbol("mask", 0.85)
		_update_all()
	)
	svb.add_child(b_cycle)

	svb.add_child(HSeparator.new())
	svb.add_child(Palette.make_section_label("当前范式与训练目标", Palette.GOLD))

	_info_rtl = RichTextLabel.new()
	_info_rtl.bbcode_enabled = true
	_info_rtl.fit_content = true
	_info_rtl.scroll_active = false
	_info_rtl.add_theme_font_override("normal_font", Palette.font_ui)
	_info_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_info_rtl)


func step_forward() -> void:
	if _paradigm == Paradigm.GPT:
		_gpt_step = 1 + (_gpt_step % (SRC_TOKENS.size() - 1))
	elif _paradigm == Paradigm.BERT:
		_bert_mask_idx = (_bert_mask_idx + 1) % SRC_TOKENS.size()
	else:
		_t5_step = (_t5_step + 1) % (TGT_TOKENS.size() - 1)
	pulse_symbol("mask", 0.7)
	_update_all()


func reset_lab() -> void:
	_auto_demo = false
	if _auto_btn != null:
		_auto_btn.set_pressed_no_signal(false)
		_auto_btn.text = "▶ 自动演示"
	_gpt_step = 4
	_bert_mask_idx = 4
	_t5_step = 2
	_update_all()


func _process(delta: float) -> void:
	if not _auto_demo:
		return
	_auto_timer += delta
	if _auto_timer >= 1.25:
		_auto_timer = 0.0
		step_forward()


func _update_all() -> void:
	if _paradigm == Paradigm.GPT:
		_info_rtl.text = (
			"[b][color=%s]GPT · Decoder-only 因果自回归[/color][/b]\n" +
			"• 当前正在预测第 %d 词：[color=%s]「%s」[/color]\n" +
			"• 仅允许看见前文 t ≤ %d 的词，未来全部被 -∞ 锁死。\n" +
			"• 优势：天然统一问答、推理、代码与多模态生成！"
		) % [Palette.HEX_CYAN, _gpt_step + 1, Palette.HEX_GOLD, SRC_TOKENS[_gpt_step], _gpt_step]
		emit_formula(
			"因果自回归语言模型 · GPT (Causal LM)",
			[
				{"key": "mask", "text": "Attn = softmax(QKᵀ/√d_k + M_causal)·V", "color": Palette.HEX_CYAN},
				{"key": "", "text": "  |  ", "color": Palette.HEX_MUTED},
				{"key": "obj", "text": "P(x) = Π P(x_t | x_{<t})", "color": Palette.HEX_GOLD}
			],
			"[color=%s]M_ij = 0 (j≤i) , -∞ (j>i)[/color]  [color=%s]Step t=%d → %s[/color]" % [
				Palette.HEX_CORAL, Palette.HEX_GOLD, _gpt_step + 1, SRC_TOKENS[_gpt_step]
			],
			"下三角因果掩码杜绝偷看未来，把整句概率分解为逐词预测下一个 Token。",
			"现代大语言模型（GPT / Llama / Qwen / DeepSeek）的统一预训练目标。",
			"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [color=#38BDF8][b]M_causal[/b][/color]：下三角为 0（可见）、严格上三角为 -∞（屏蔽），经 Softmax 后未来权重严格为 0。\n• [color=#FBBF24][b]P(x_t | x_{<t})[/b][/color]：只根据历史前缀 x_1…x_{t-1} 预测下一个词的概率分布，并用 1.5 节的交叉熵（等价于 Forward KL）训练！"
		)
	elif _paradigm == Paradigm.BERT:
		_info_rtl.text = (
			"[b][color=%s]BERT · Encoder-only 双向掩码[/color][/b]\n" +
			"• 当前挖空 [MASK] 位置：[color=%s]「%s」[/color]\n" +
			"• 掩码矩阵全为 0（双向全可见），同时汇聚左侧与右侧全部上下文。\n" +
			"• 优势：医学实体识别、文本检索与表征嵌入（如 BioBERT/PubMedBERT）。"
		) % [Palette.HEX_EMERALD, Palette.HEX_GOLD, SRC_TOKENS[_bert_mask_idx]]
		emit_formula(
			"双向掩码语言模型 · BERT (MLM)",
			[
				{"key": "mask", "text": "M_ij = 0 (∀ i,j)", "color": Palette.HEX_EMERALD},
				{"key": "", "text": "   |   ", "color": Palette.HEX_MUTED},
				{"key": "obj", "text": "L_MLM = -Σ_{i∈Mask} log P(x_i | x_{\\Mask})", "color": Palette.HEX_CYAN}
			],
			"[color=%s]Mask=[%d] (%s)[/color]  [color=%s]Context: Left + Right Bidirectional[/color]" % [
				Palette.HEX_GOLD, _bert_mask_idx + 1, SRC_TOKENS[_bert_mask_idx], Palette.HEX_EMERALD
			],
			"无遮挡双向注意力同时吸收左右语境，通过「完形填空」练就极强语义表征。",
			"判别式/检索式预训练代表（BERT / BioBERT / ClinicalBERT）。",
			"[b][color=#34D399]一、逐符号拆解[/color][/b]\n• [color=#34D399][b]M_ij = 0[/b][/color]：所有词两两互通，不存在未来屏蔽。\n• [color=#38BDF8][b]x_{\\Mask}[/b][/color]：随机遮住 15% 词元后的上下文，模型需利用双侧线索猜出被遮词。"
		)
	else:
		_info_rtl.text = (
			"[b][color=%s]T5 / BART · Encoder-Decoder[/color][/b]\n" +
			"• 左侧编码器双向读懂完整影像描述；\n" +
			"• 右侧解码器通过 [color=%s]Cross-Attention[/color]（Q 来自解码器，K/V 来自编码器）逐词生成摘要。\n" +
			"• 当前输出词：[color=%s]「%s」[/color]"
		) % [Palette.HEX_VIOLET, Palette.HEX_GOLD, Palette.HEX_CYAN, TGT_TOKENS[_t5_step + 1]]
		emit_formula(
			"编码-解码跨注意力 · T5 / Seq2Seq",
			[
				{"key": "mask", "text": "CrossAttn(Q_dec, K_enc, V_enc)", "color": Palette.HEX_GOLD},
				{"key": "", "text": "  |  ", "color": Palette.HEX_MUTED},
				{"key": "obj", "text": "P(y | x) = Π P(y_t | y_{<t}, Enc(x))", "color": Palette.HEX_VIOLET}
			],
			"[color=%s]Enc: Bidirectional[/color]  [color=%s]Dec: Causal[/color]  [color=%s]Out: %s[/color]" % [
				Palette.HEX_EMERALD, Palette.HEX_CYAN, Palette.HEX_GOLD, TGT_TOKENS[_t5_step + 1]
			],
			"编码器双向读源文、解码器因果写目标，靠 Cross-Attention 搭桥。",
			"经典序列到序列（翻译、病历摘要、早期多模态对齐）架构。",
			"[b][color=#A78BFA]一、逐符号拆解[/color][/b]\n• [b]Enc(x)[/b]：双向编码器把整段输入编成上下文记忆 K_enc, V_enc。\n• [color=#FBBF24][b]CrossAttn(Q_dec, K_enc, V_enc)[/b][/color]：解码器拿当前已写内容发问 Q_dec，去编码器记忆里查资料，再自回归写出下一个目标词 y_t。"
		)
	_canvas.queue_redraw()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 120.0 or sz.y < 120.0:
		return

	if _paradigm == Paradigm.T5:
		_draw_t5(sz)
		return

	var n := SRC_TOKENS.size()
	var split_x := sz.x * 0.48

	# --- Left Zone: N x N Attention Mask Matrix ---
	var m_side := minf(split_x - 76.0, sz.y - 102.0)
	var mx := 58.0
	var my := (sz.y - m_side) * 0.5 + 14.0
	var title_l := "① GPT 因果掩码 M（上三角 -∞ 禁止偷看未来）" if _paradigm == Paradigm.GPT else "① BERT 双向全可见掩码 M（全部为 0）"
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(14, 24), title_l, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.CYAN if _paradigm == Paradigm.GPT else Palette.EMERALD)

	var cell := m_side / float(n)
	for r in range(n):
		var is_active_row := (r == _gpt_step - 1) if _paradigm == Paradigm.GPT else (r == _bert_mask_idx)
		Palette.draw_text(_canvas, Palette.font_ui, Vector2(mx - 44.0, my + (float(r) + 0.65) * cell), SRC_TOKENS[r].left(2), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD if is_active_row else Palette.TEXT_MUTED)
		Palette.draw_text(_canvas, Palette.font_ui, Vector2(mx + float(r) * cell + 4.0, my - 8.0), SRC_TOKENS[r].left(2), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)
		for c in range(n):
			var allowed := (c <= r) if _paradigm == Paradigm.GPT else true
			var cr := Rect2(Vector2(mx + float(c) * cell, my + float(r) * cell), Vector2(cell - 1.5, cell - 1.5))
			if allowed:
				var base := Palette.CYAN if _paradigm == Paradigm.GPT else Palette.EMERALD
				var alpha := 0.58 if is_active_row else 0.26
				_canvas.draw_rect(cr, Color(base.r, base.g, base.b, alpha), true)
				_canvas.draw_rect(cr, Palette.GOLD if is_active_row else Color(base.r, base.g, base.b, 0.5), false, 1.5 if is_active_row else 0.8)
				Palette.draw_text(_canvas, Palette.font_math, cr.position + Vector2(cell * 0.32, cell * 0.65), "✓", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE if is_active_row else base)
			else:
				_canvas.draw_rect(cr, Color(0.24, 0.07, 0.12, 0.72), true)
				_canvas.draw_rect(cr, Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.45), false, 0.8)
				Palette.draw_text(_canvas, Palette.font_math, cr.position + Vector2(cell * 0.16, cell * 0.65), "-∞", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.CORAL)

	# --- Right Zone: Live Generation / Masked Fill Visualizer ---
	var rx0 := split_x + 18.0
	var rw := sz.x - rx0 - 18.0
	var title_r := "② 自回归逐词预测（仅看前文 → 预测下一词）" if _paradigm == Paradigm.GPT else "② 双向完形填空（左右上下文同时汇聚）"
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx0, 24), title_r, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)

	var cw := minf((rw - float(n - 1) * 5.0) / float(n), 62.0)
	var gap := (rw - cw * float(n)) / float(maxi(n - 1, 1))
	var row_y := sz.y * 0.56

	if _paradigm == Paradigm.GPT:
		# Highlight visible prefix [0.._gpt_step-1] feeding into predicted next token [_gpt_step]
		var target_center := Vector2(rx0 + float(_gpt_step) * (cw + gap) + cw * 0.5, row_y)
		for i in range(_gpt_step):
			var src_c := Vector2(rx0 + float(i) * (cw + gap) + cw * 0.5, row_y)
			var pts := PackedVector2Array()
			var arch := 34.0 + absf(target_center.x - src_c.x) * 0.40
			for s in range(19):
				var t := float(s) / 18.0
				pts.append(Vector2(lerpf(src_c.x, target_center.x, t), row_y - sin(t * PI) * arch))
			Palette.draw_glow_polyline(_canvas, pts, Palette.CYAN, 2.0, 0.28)
		for i in range(n):
			var rx := rx0 + float(i) * (cw + gap)
			var r := Rect2(Vector2(rx, row_y), Vector2(cw, 36.0))
			if i < _gpt_step:
				_canvas.draw_rect(r, Color(0.09, 0.19, 0.30, 0.96), true)
				_canvas.draw_rect(r, Palette.CYAN, false, 1.5)
				Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(6, 23), SRC_TOKENS[i], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)
			elif i == _gpt_step:
				_canvas.draw_rect(r, Color(0.28, 0.20, 0.06, 0.98), true)
				_canvas.draw_rect(r, Palette.GOLD, false, 2.4)
				Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(6, 23), SRC_TOKENS[i], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)
				Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(4, 54), "▲ 预测", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
			else:
				_canvas.draw_rect(r, Color(0.10, 0.08, 0.12, 0.65), true)
				_canvas.draw_rect(r, Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.45), false, 1.0)
				Palette.draw_text(_canvas, Palette.font_math, r.position + Vector2(12, 23), "🔒", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CORAL)
	else:
		# BERT: arcs from BOTH left and right converge onto [MASK]
		var mask_c := Vector2(rx0 + float(_bert_mask_idx) * (cw + gap) + cw * 0.5, row_y)
		for i in range(n):
			if i == _bert_mask_idx:
				continue
			var src_c := Vector2(rx0 + float(i) * (cw + gap) + cw * 0.5, row_y)
			var pts := PackedVector2Array()
			var arch := 34.0 + absf(mask_c.x - src_c.x) * 0.42
			for s in range(19):
				var t := float(s) / 18.0
				pts.append(Vector2(lerpf(src_c.x, mask_c.x, t), row_y - sin(t * PI) * arch))
			Palette.draw_glow_polyline(_canvas, pts, Palette.EMERALD, 2.0, 0.28)
		for i in range(n):
			var rx := rx0 + float(i) * (cw + gap)
			var r := Rect2(Vector2(rx, row_y), Vector2(cw, 36.0))
			if i == _bert_mask_idx:
				_canvas.draw_rect(r, Color(0.28, 0.20, 0.06, 0.98), true)
				_canvas.draw_rect(r, Palette.GOLD, false, 2.4)
				Palette.draw_text(_canvas, Palette.font_math, r.position + Vector2(5, 23), "[MASK]", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)
				Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(4, 54), "→ " + SRC_TOKENS[i], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)
			else:
				_canvas.draw_rect(r, Color(0.08, 0.20, 0.18, 0.96), true)
				_canvas.draw_rect(r, Palette.EMERALD, false, 1.5)
				Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(6, 23), SRC_TOKENS[i], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)


func _draw_t5(sz: Vector2) -> void:
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16, 24), "T5 / Seq2Seq · 双向编码器 → Cross-Attention 跨注意力桥 → 因果解码器", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.VIOLET)

	var enc_y := sz.y * 0.26
	var dec_y := sz.y * 0.72
	var n_src := SRC_TOKENS.size()
	var n_tgt := TGT_TOKENS.size()

	# Draw Encoder tokens (top row, bidirectional emerald)
	var pad_x := 44.0
	var uw := sz.x - pad_x * 2.0
	var cw_s := minf((uw - float(n_src - 1) * 10.0) / float(n_src), 84.0)
	var gap_s := (uw - cw_s * float(n_src)) / float(maxi(n_src - 1, 1))
	var enc_centers: Array[Vector2] = []
	for i in range(n_src):
		var rx := pad_x + float(i) * (cw_s + gap_s)
		var r := Rect2(Vector2(rx, enc_y), Vector2(cw_s, 38.0))
		enc_centers.append(Vector2(rx + cw_s * 0.5, enc_y + 38.0))
		_canvas.draw_rect(r, Color(0.08, 0.20, 0.18, 0.96), true)
		_canvas.draw_rect(r, Palette.EMERALD, false, 1.6)
		Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(10, 24), SRC_TOKENS[i], HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color.WHITE)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad_x, enc_y - 12), "Encoder 源文本（双向全可见 · 提供 K_enc, V_enc）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD)

	# Draw Decoder tokens (bottom row, causal violet/cyan)
	var dec_w := uw * 0.65
	var dec_x0 := (sz.x - dec_w) * 0.5
	var cw_t := minf((dec_w - float(n_tgt - 1) * 14.0) / float(n_tgt), 98.0)
	var gap_t := (dec_w - cw_t * float(n_tgt)) / float(maxi(n_tgt - 1, 1))
	var cur_dec_center := Vector2(dec_x0 + float(_t5_step) * (cw_t + gap_t) + cw_t * 0.5, dec_y)

	# Glowing Golden Cross-Attention rays from ALL Encoder tokens -> current Decoder Query!
	for i in range(n_src):
		var strong := (i == 3 or i == 4 or i == 6)
		Palette.draw_glow_arrow(_canvas, enc_centers[i], cur_dec_center, Palette.GOLD if strong else Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.35), 2.4 if strong else 1.2, 8.0)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(sz.x * 0.5 - 88, (enc_y + dec_y) * 0.5 + 16), "Cross-Attention 跨注意力", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)

	for j in range(n_tgt):
		var rx := dec_x0 + float(j) * (cw_t + gap_t)
		var r := Rect2(Vector2(rx, dec_y), Vector2(cw_t, 38.0))
		if j <= _t5_step:
			_canvas.draw_rect(r, Color(0.14, 0.12, 0.28, 0.96), true)
			_canvas.draw_rect(r, Palette.GOLD if j == _t5_step else Palette.VIOLET, false, 2.2 if j == _t5_step else 1.5)
			Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(10, 24), TGT_TOKENS[j], HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color.WHITE)
		elif j == _t5_step + 1:
			_canvas.draw_rect(r, Color(0.24, 0.18, 0.06, 0.96), true)
			_canvas.draw_rect(r, Palette.GOLD, false, 2.2)
			Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(10, 24), TGT_TOKENS[j], HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)
			Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(6, 56), "▲ 下一步生成", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
		else:
			_canvas.draw_rect(r, Color(0.08, 0.08, 0.13, 0.6), true)
			_canvas.draw_rect(r, Palette.PANEL_BORDER, false, 1.0)
			Palette.draw_text(_canvas, Palette.font_math, r.position + Vector2(20, 24), "…", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.TEXT_DIM)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(dec_x0, dec_y + 72), "Decoder 目标摘要（因果自回归 · 发出 Q_dec）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.VIOLET)
