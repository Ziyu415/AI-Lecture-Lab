extends Node
## Global Bilingual Localization Engine (Simplified Chinese <-> English).
## Persists user language choice & startup language picker preference cleanly.

signal language_changed(new_lang: String)

const SETTINGS_PATH := "user://settings.cfg"
const Dict := preload("res://scripts/core/i18n_dict.gd")

var lang: String = "en"
var show_picker_on_startup: bool = true

var _sorted_keys: Array[String] = []
var _cache: Dictionary = {}
var _cjk_regex: RegEx
var _multi_space_regex: RegEx


func _ready() -> void:
	_cjk_regex = RegEx.new()
	_cjk_regex.compile("[\\x{4e00}-\\x{9fff}]")
	_multi_space_regex = RegEx.new()
	_multi_space_regex.compile("[ ]{2,}")
	_build_sorted_phrases()
	load_prefs()


func _build_sorted_phrases() -> void:
	_sorted_keys.clear()
	for k in Dict.PHRASES.keys():
		_sorted_keys.append(str(k))
	_sorted_keys.sort_custom(func(a: String, b: String) -> bool:
		if a.length() != b.length():
			return a.length() > b.length()
		return a < b
	)


func is_en() -> bool:
	return lang == "en"


func is_zh() -> bool:
	return lang != "en"


func t(zh: String, en: String) -> String:
	return en if lang == "en" else zh


func set_language(new_lang: String, save: bool = true) -> void:
	var norm := "en" if new_lang == "en" else "zh"
	if norm == lang:
		if save:
			save_prefs()
		return
	lang = norm
	_cache.clear()
	if save:
		save_prefs()
	language_changed.emit(lang)


func set_show_picker_on_startup(show_flag: bool) -> void:
	show_picker_on_startup = show_flag
	save_prefs()


func load_prefs() -> void:
	var cfg := ConfigFile.new()
	if cfg.load(SETTINGS_PATH) == OK:
		lang = "zh" if str(cfg.get_value("ui", "lang", "en")) == "zh" else "en"
		show_picker_on_startup = bool(cfg.get_value("ui", "show_lang_picker", true))


func save_prefs() -> void:
	var cfg := ConfigFile.new()
	cfg.load(SETTINGS_PATH)
	cfg.set_value("ui", "lang", lang)
	cfg.set_value("ui", "show_lang_picker", show_picker_on_startup)
	cfg.save(SETTINGS_PATH)


func has_cjk(s: String) -> bool:
	if s.is_empty() or _cjk_regex == null:
		return false
	return _cjk_regex.search(s) != null


func tr_text(s: String) -> String:
	if lang != "en" or s.is_empty() or not has_cjk(s):
		return s
	if _cache.has(s):
		return str(_cache[s])
	if Dict.EXACT.has(s):
		var exact_res := str(Dict.EXACT[s])
		_cache[s] = exact_res
		return exact_res

	var out := s
	# Normalize full-width Chinese punctuation first
	out = out.replace("：", ": ")
	out = out.replace("（", " (")
	out = out.replace("）", ") ")
	out = out.replace("，", ", ")
	out = out.replace("。", ". ")
	out = out.replace("、", ", ")
	out = out.replace("；", "; ")
	out = out.replace("！", "! ")
	out = out.replace("？", "? ")
	out = out.replace("「", "\"")
	out = out.replace("」", "\"")
	out = out.replace("『", "\"")
	out = out.replace("』", "\"")
	out = out.replace("“", "\"")
	out = out.replace("”", "\"")
	out = out.replace("《", "\"")
	out = out.replace("》", "\"")
	out = out.replace("①", "1.")
	out = out.replace("②", "2.")
	out = out.replace("③", "3.")
	out = out.replace("④", "4.")
	out = out.replace("⑤", "5.")
	out = out.replace("⑥", "6.")

	for key in _sorted_keys:
		if out.find(key) != -1:
			out = out.replace(key, str(Dict.PHRASES[key]))
			if not has_cjk(out):
				break

	# Clean up spacing around punctuation while preserving newlines
	var lines := out.split("\n")
	for i in range(lines.size()):
		var ln: String = _multi_space_regex.sub(lines[i], " ", true).strip_edges()
		ln = ln.replace(" ,", ",").replace(" .", ".").replace(" :", ":").replace(" )", ")").replace("( ", "(").replace(" !", "!").replace(" ?", "?")
		lines[i] = ln
	out = "\n".join(lines)

	# Cap cache size gently
	if _cache.size() > 4000:
		_cache.clear()
	_cache[s] = out
	return out


## Automatically localize any Control subtree when in EN mode (skips already-English nodes fast)
func localize_tree(node: Node) -> void:
	if lang != "en" or node == null:
		return
	if node is OptionButton:
		var opt := node as OptionButton
		for i in range(opt.item_count):
			var it := opt.get_item_text(i)
			if has_cjk(it):
				opt.set_item_text(i, tr_text(it))
	elif node is Button: # covers Button, CheckButton, CheckBox, HelpBadge
		var btn := node as Button
		if has_cjk(btn.text):
			btn.text = tr_text(btn.text)
		if has_cjk(btn.tooltip_text):
			btn.tooltip_text = tr_text(btn.tooltip_text)
	elif node is Label:
		var lbl := node as Label
		if has_cjk(lbl.text):
			lbl.text = tr_text(lbl.text)
	elif node is RichTextLabel:
		var rtl := node as RichTextLabel
		if has_cjk(rtl.text):
			rtl.text = tr_text(rtl.text)

	for ch in node.get_children():
		localize_tree(ch)
