class_name FormulaDock
extends PanelContainer
## Always-on minimal core formula dock with live symbol highlight pulses,
## responsive wrapping (zero horizontal overflow at 1280x720+), and optional '?' help.

var _title_label: Label
var _help_badge: HelpBadge
var _formula_rtl: RichTextLabel
var _sub_rtl: RichTextLabel
var _legend_label: Label

var _tokens: Array = []
var _highlight_timers: Dictionary = {}
var _dirty: bool = false


func _ready() -> void:
	add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.055, 0.078, 0.130, 0.94),
		Color(0.22, 0.34, 0.54, 0.90),
		10,
		1
	))
	custom_minimum_size = Vector2(0, 74)
	clip_contents = true

	var hbox := HBoxContainer.new()
	hbox.add_theme_constant_override("separation", 16)
	add_child(hbox)

	# Left: Core formula title + formula expression
	var left_box := VBoxContainer.new()
	left_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	left_box.size_flags_stretch_ratio = 1.15
	left_box.add_theme_constant_override("separation", 2)
	hbox.add_child(left_box)

	var title_row := HBoxContainer.new()
	title_row.add_theme_constant_override("separation", 6)
	left_box.add_child(title_row)

	_title_label = Label.new()
	_title_label.add_theme_font_override("font", Palette.font_bold)
	_title_label.add_theme_font_size_override("font_size", 12)
	_title_label.add_theme_color_override("font_color", Palette.TEXT_MUTED)
	title_row.add_child(_title_label)

	_help_badge = HelpBadge.new("核心公式讲解", "", "")
	title_row.add_child(_help_badge)

	_formula_rtl = RichTextLabel.new()
	_formula_rtl.bbcode_enabled = true
	_formula_rtl.fit_content = false
	_formula_rtl.scroll_active = false
	_formula_rtl.autowrap_mode = TextServer.AUTOWRAP_OFF
	_formula_rtl.custom_minimum_size = Vector2(0, 30)
	_formula_rtl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_formula_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_formula_rtl.add_theme_font_override("bold_font", Palette.font_math)
	_formula_rtl.add_theme_font_size_override("normal_font_size", 20)
	_formula_rtl.add_theme_font_size_override("bold_font_size", 20)
	left_box.add_child(_formula_rtl)

	hbox.add_child(VSeparator.new())

	# Right: Live numeric substitution + intuition one-liner
	var right_box := VBoxContainer.new()
	right_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	right_box.size_flags_stretch_ratio = 1.25
	right_box.alignment = BoxContainer.ALIGNMENT_CENTER
	right_box.add_theme_constant_override("separation", 3)
	hbox.add_child(right_box)

	_sub_rtl = RichTextLabel.new()
	_sub_rtl.bbcode_enabled = true
	_sub_rtl.fit_content = false
	_sub_rtl.scroll_active = false
	_sub_rtl.autowrap_mode = TextServer.AUTOWRAP_OFF
	_sub_rtl.custom_minimum_size = Vector2(0, 22)
	_sub_rtl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_sub_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_sub_rtl.add_theme_font_override("bold_font", Palette.font_math)
	_sub_rtl.add_theme_font_size_override("normal_font_size", 14)
	_sub_rtl.add_theme_font_size_override("bold_font_size", 14)
	right_box.add_child(_sub_rtl)

	_legend_label = Label.new()
	_legend_label.add_theme_font_size_override("font_size", 12)
	_legend_label.add_theme_color_override("font_color", Palette.TEXT_MUTED)
	_legend_label.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	_legend_label.clip_text = true
	right_box.add_child(_legend_label)

	Palette.font_scale_changed.connect(_on_font_scale_changed)


func _on_font_scale_changed(s: float) -> void:
	_formula_rtl.add_theme_font_size_override("normal_font_size", int(round(20.0 * s)))
	_formula_rtl.add_theme_font_size_override("bold_font_size", int(round(20.0 * s)))
	_sub_rtl.add_theme_font_size_override("normal_font_size", int(round(14.0 * s)))
	_sub_rtl.add_theme_font_size_override("bold_font_size", int(round(14.0 * s)))
	_legend_label.add_theme_font_size_override("font_size", int(round(12.0 * s)))


func set_formula(spec: Dictionary) -> void:
	var title_str := I18n.tr_text(str(spec.get("title", I18n.t("核心公式", "Core Formula"))))
	_title_label.text = title_str
	_tokens = spec.get("tokens", [])
	_sub_rtl.text = I18n.tr_text(str(spec.get("live_sub", "")))
	_legend_label.text = I18n.tr_text(str(spec.get("legend", "")))
	var h_sum := I18n.tr_text(str(spec.get("help_summary", "")))
	var h_det := I18n.tr_text(str(spec.get("help_detail", "")))
	_help_badge.help_title = I18n.t("公式拆解 · ", "Formula · ") + title_str
	_help_badge.help_summary = h_sum if not h_sum.is_empty() else _legend_label.text
	_help_badge.help_detail = h_det if not h_det.is_empty() else _help_badge.help_summary
	_help_badge.visible = not _help_badge.help_summary.is_empty()
	_render_formula()


func highlight_symbol(symbol_key: String, duration: float = 0.75) -> void:
	if symbol_key.is_empty():
		return
	_highlight_timers[symbol_key] = maxf(float(_highlight_timers.get(symbol_key, 0.0)), duration)
	_dirty = true


func _process(delta: float) -> void:
	if _highlight_timers.is_empty():
		return
	var expired: Array = []
	for k in _highlight_timers.keys():
		var rem: float = float(_highlight_timers[k]) - delta
		if rem <= 0.0:
			expired.append(k)
		else:
			_highlight_timers[k] = rem
		_dirty = true
	for k in expired:
		_highlight_timers.erase(k)
	if _dirty:
		_render_formula()
		_dirty = false


func _render_formula() -> void:
	var out := ""
	for item in _tokens:
		var tok: Dictionary = item
		var key: String = str(tok.get("key", ""))
		var txt: String = str(tok.get("text", ""))
		var col: String = str(tok.get("color", Palette.HEX_TEXT))
		var active: float = float(_highlight_timers.get(key, 0.0))
		if active > 0.0 and not key.is_empty():
			var bg_c := Color(col)
			var alpha: float = clampf(active * 1.4, 0.15, 0.50)
			var bg_hex := Color(bg_c.r, bg_c.g, bg_c.b, alpha).to_html(true)
			out += "[bgcolor=#%s][b][color=#FFFFFF] %s [/color][/b][/bgcolor]" % [bg_hex, txt]
		else:
			out += "[color=%s]%s[/color]" % [col, txt]
	_formula_rtl.text = out
