-- 全拼、别家双拼下按非字母键时，别让 Rime 把内部编码当原文上屏。两种情况：
--
-- 1. 打成邮箱或网址时（abc@、www.、http:），把输入换回打的字母（#4）。
--
-- 全拼的输入在 Rime 里是内部编码（abc 是 aabVcV，见 nova_quanpin.lua）。方案的 recognizer
-- 会把「输入 + 这个键」整段当邮箱、网址原样上屏，不换的话上屏的就是内部编码。
-- 这个处理器排在 recognizer 前面：换成 nova_qp_raw 加上这个键，直接收下这个键。
-- 输入里有了非字母，nova_quanpin 进入 passthrough，后面的键都由 recognizer 接着收。
--
-- 2. 没有候选时按标点（，。！、= 等），Rime 会把输入原样连同标点上屏，小鹤 will 上屏成 widl，
--    （nova-windows#9）。这里先上屏 nova_qp_raw、清空输入，再把这个键交给 punctuator 出标点。
--    回车、空格在 nova_tree_keys 处理；数字、' 没有候选时不上屏，不管。
--
-- 自然码不生效：nova_qp_raw 为空，输入本来就是打的字母。

local quanpin = require("nova_quanpin")

-- 3. 打邮箱、网址的用户名部分（nova-windows#40）：@ 之前的数字和 . _ 也要原样留下。
--    - 数字：词块面板没有这个编号的备选时（原来吞掉、什么都不做），由 nova_tree_keys 换成原样字母；
--      有编号时照常选备选（nihao2 选第 2 个）。
--    - . 和 _：首选就是打的这个英文词时（test、john），接在后面；首选是中文时照常出中文标点（a. 是「啊。」）。
--    换过之后输入是原样的字母串，nova_raw_str 记下换的那一刻的输入：输入还以它开头时，字母、数字和 - _ .
--    都接在后面，整段由下面的 seg 标成一段原样上屏（回车、空格），打 @ 以后归 recognizer 的 email。
local RAW_STR = "^[A-Za-z][-_.0-9A-Za-z]*$"
local BACKSPACE = 0xff08

local function raw_mode(ctx)
    local prefix = ctx:get_property("nova_raw_str") or ""
    local input = ctx.input
    return prefix ~= "" and input:sub(1, #prefix) == prefix and input:match(RAW_STR) ~= nil
end

-- 用户打的字母：全拼、别家双拼在 nova_qp_raw，自然码就是输入。不是纯字母时返回 nil。
local function typed_letters(ctx)
    local raw = (ctx:get_property("nova_qp_raw") or ""):gsub("'", "")
    if raw == "" and ctx:get_option("zrm") then raw = ctx.input end
    return raw:match("^%a+$")
end

local function enter_raw(ctx, text)
    ctx:set_property("nova_raw_str", text)
    ctx.input = text
end

local function typed_link(raw, ch)
    local typed = raw .. ch
    if ch == "@" then return raw:match("^%a[%a']*$") ~= nil end
    return typed:match("^www%.") or typed:match("^https?:") or typed:match("^ftp[.:]")
        or typed:match("^mailto:") or typed:match("^file:")
end

local function func(key, env)
    if key:release() or key:alt() or key:super() or key:ctrl() then return 2 end
    local ctx = env.engine.context
    if ctx.input == "" and (ctx:get_property("nova_raw_str") or "") ~= "" then ctx:set_property("nova_raw_str", "") end
    local code = key.keycode
    -- 退格删掉原样字母串（test1、test@）最后一个非字母、剩下全是字母时：全拼、别家双拼的输入要换回内部编码，
    -- 不然 nova_quanpin 还在 passthrough，test 被当成编码（出「特」），空格也上屏不了。清掉这一句、
    -- 按原样重新打这几个字母，和直接打一样。自然码的输入本来就是打的字母，不用管。
    if code == BACKSPACE and not ctx:get_option("zrm") and not ctx:get_option("ascii_mode")
       and (ctx:get_property("nova_cursor") or "") == "" and ctx.input:match("[^%a]") then
        local rest = ctx.input:sub(1, -2)
        if rest:match("^[a-z]+$") then
            require("nova_tree_keys").clear_clause(ctx)
            for c in rest:gmatch(".") do env.engine:process_key(KeyEvent(c)) end
            return 1
        end
    end
    if code < 0x21 or code > 0x7e then return 2 end
    if ctx.input == "" or ctx:get_option("ascii_mode") then return 2 end
    local ch = string.char(code)
    if raw_mode(ctx) then
        if ch:match("[-_.0-9A-Za-z]") then
            ctx.input = ctx.input .. ch
            return 1
        end
        return 2
    end
    if (code >= 0x61 and code <= 0x7a) or (code >= 0x41 and code <= 0x5a) then return 2 end
    -- 光标在输入中间时不管。
    if (ctx:get_property("nova_cursor") or "") ~= "" then return 2 end
    -- 0 不是选备选的编号（1～9 才是），原来输入中按 0 什么都不做：和没有编号的数字一样原样接上。
    if ch == "0" and ctx.input:match("^%a+$") then
        local typed = typed_letters(ctx)
        if typed then
            enter_raw(ctx, typed .. ch)
            return 1
        end
    end
    if (ch == "." or ch == "_") and ctx.input:match("^%a+$") then
        local typed = typed_letters(ctx)
        local seg = ctx.composition:back()
        local top = typed and seg and seg.start == 0 and seg.menu:prepare(1) > 0 and seg.menu:get_candidate_at(0)
        if top and top._end == #ctx.input and top.text == typed then
            enter_raw(ctx, typed .. ch)
            return 1
        end
    end
    local raw = ctx:get_property("nova_qp_raw") or ""
    if raw == "" or not ctx.input:match("^%a+$") then return 2 end
    if typed_link(raw, ch) then
        ctx.input = raw:gsub("'", "") .. ch
        return 1
    end
    if raw == ctx.input or (code >= 0x30 and code <= 0x39) or ch == "'" then return 2 end
    -- 用 ; 的双拼方案（微软、搜狗的 ing，见插件 manifest 的 semicolon），; 是韵母键，归 nova_quanpin。
    if ch == ";" and quanpin.uses_semicolon(ctx) then return 2 end
    local seg = ctx.composition:back()
    if not seg or seg.menu:prepare(1) > 0 then return 2 end
    env.engine:commit_text(raw)
    ctx:clear()
    return 2
end

-- Segmentor：原样字母串（见上面 3）整段一段，不进拼音；没有候选，回车、空格上屏原样的字母。
-- 由 nova_table.seg 在不是形码时调用（matcher 前面唯一的 Lua segmentor）。
local function seg(segmentation, env)
    local ctx = env.engine.context
    if segmentation:get_current_start_position() ~= 0 or not raw_mode(ctx) then return true end
    local s = Segment(0, #segmentation.input)
    s.tags = Set { "nova_raw_str" }
    segmentation:add_segment(s)
    return false
end

return { func = func, seg = seg, enter_raw = enter_raw, typed_letters = typed_letters }
