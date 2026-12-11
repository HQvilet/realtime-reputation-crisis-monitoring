-- ============================================================================
-- 02_seed_data.sql
-- Seed initial brand registry with 14 monitored brands (Streamlined schema)
-- ============================================================================

INSERT INTO brand_registry (
    brand_id,
    canonical_name,
    aliases,
    products,
    domains,
    ambiguous_aliases,
    target_languages,
    description,
    is_active
) VALUES
(
    'vinfast',
    'VinFast',
    '["vinfast", "vin fast", "vinfat", "vinphat", "vin-fast", "hãng xe vinfast", "ô tô vinfast"]'::jsonb,
    '["vf3", "vf5", "vf6", "vf7", "vf8", "vf9", "vf e34", "vfe34", "fadil", "lux a", "lux sa", "lux a2.0", "lux sa2.0", "klara", "feliz", "vento", "theon", "evo200"]'::jsonb,
    '["vinfastauto.com", "vinfastauto.us", "vinfast.vn"]'::jsonb,
    '[{"alias": "vf", "contextual_cues": ["xe", "ô tô", "oto", "pin", "trạm sạc", "tram sac", "ev", "car", "electric vehicle", "tài xế", "tai xe", "hãng xe", "triệu hồi", "sạc pin", "xanh sm", "gsm"], "min_cues_required": 1}]'::jsonb,
    '["vi", "en"]'::jsonb,
    'VinFast là nhà sản xuất ô tô và xe máy điện thông minh của tập đoàn Vingroup Việt Nam, sản xuất các dòng xe điện EV thông minh như VF3, VF5, VF8, VF9.',
    TRUE
),
(
    'shopee',
    'Shopee',
    '["shopee", "shoppee", "shope", "shop pi", "shop pee", "xốp pi", "xốp pee", "sàn shopee"]'::jsonb,
    '["shopeepay", "shopee pay", "shopeefood", "shopee food", "shopee mall", "shopee xu", "spaylater", "s-paylater"]'::jsonb,
    '["shopee.vn", "shopee.com"]'::jsonb,
    '[]'::jsonb,
    '["vi", "en"]'::jsonb,
    'Shopee là nền tảng thương mại điện tử trực tuyến hàng đầu Đông Nam Á, cung cấp dịch vụ mua sắm, ví ShopeePay và giao đồ ăn ShopeeFood.',
    TRUE
),
(
    'lazada',
    'Lazada',
    '["lazada", "laz", "la za da", "la-za-da", "sàn lazada"]'::jsonb,
    '["lazmall", "laz mall", "lazada express", "lex", "lazcoin", "lazada logistics"]'::jsonb,
    '["lazada.vn", "lazada.com"]'::jsonb,
    '[{"alias": "laz", "contextual_cues": ["sàn", "mua hàng", "đơn hàng", "shop", "e-commerce", "giao hàng", "voucher", "mall", "shopee", "tiki"], "min_cues_required": 1}]'::jsonb,
    '["vi", "en"]'::jsonb,
    'Lazada là sàn thương mại điện tử thuộc tập đoàn Alibaba hoạt động tại Đông Nam Á và Việt Nam.',
    TRUE
),
(
    'grab',
    'Grab',
    '["grab", "hãng grab", "xe grab", "ứng dụng grab", "app grab"]'::jsonb,
    '["grabcar", "grab car", "grabbike", "grab bike", "grabfood", "grab food", "grabexpress", "grab express", "grabpay", "grab pay", "grabkitchen"]'::jsonb,
    '["grab.com", "grab.com/vn"]'::jsonb,
    '[]'::jsonb,
    '["vi", "en"]'::jsonb,
    'Grab là siêu ứng dụng cung cấp dịch vụ gọi xe công nghệ, giao đồ ăn GrabFood, giao hàng chuyển phát GrabExpress và thanh toán điện tử.',
    TRUE
),
(
    'be',
    'Be',
    '["be group", "ứng dụng be", "app be", "hãng be", "xe be"]'::jsonb,
    '["becar", "be car", "bebike", "be bike", "befood", "be food", "be delivery", "cake by vpbank"]'::jsonb,
    '["be.com.vn"]'::jsonb,
    '[{"alias": "be", "contextual_cues": ["tài xế", "tai xe", "xe", "gọi xe", "đặt xe", "chuyến đi", "cước", "cuốc xe", "ứng dụng", "app", "grab", "becar", "bebike", "befood"], "min_cues_required": 1}]'::jsonb,
    '["vi", "en"]'::jsonb,
    'Be là nền tảng gọi xe công nghệ Việt Nam do Be Group phát triển, cung cấp BeCar, BeBike và BeFood.',
    TRUE
),
(
    'vng',
    'VNG',
    '["vng", "vng corporation", "vinagame", "vina game", "tập đoàn vng", "công ty vng"]'::jsonb,
    '["zalo", "zalopay", "zalo pay", "zing", "zingplay", "zing play", "zing mp3", "vng games", "võ lâm truyền kỳ", "kiếm thế"]'::jsonb,
    '["vng.com.vn", "zalo.me", "zalopay.vn", "zingmp3.vn"]'::jsonb,
    '[{"alias": "zing", "contextual_cues": ["game", "nhạc", "mp3", "nạp thẻ", "tài khoản", "máy chủ", "vng", "bài hát"], "min_cues_required": 1}]'::jsonb,
    '["vi", "en"]'::jsonb,
    'VNG Corporation là tập đoàn công nghệ hàng đầu Việt Nam sở hữu Zalo, ZaloPay, nền tảng phân phối game và giải trí số.',
    TRUE
),
(
    'garena',
    'Garena',
    '["garena", "garena vietnam", "nhà phát hành garena"]'::jsonb,
    '["liên quân", "lien quan", "liên quân mobile", "rov", "free fire", "freefire", "fifa online 4", "fo4", "fc online"]'::jsonb,
    '["garena.vn", "lienquan.garena.vn", "ff.garena.vn"]'::jsonb,
    '[{"alias": "ff", "contextual_cues": ["game", "bắn súng", "garena", "skin", "kim cương", "tài khoản", "free fire", "quân đoàn"], "min_cues_required": 1}]'::jsonb,
    '["vi", "en"]'::jsonb,
    'Garena là nhà phát hành trò chơi điện tử và thể thao điện tử thuộc tập đoàn Sea Limited, phát hành Liên Quân Mobile và Free Fire.',
    TRUE
),
(
    'vtc_game',
    'VTC Game',
    '["vtc game", "vtcgame", "nhà phát hành vtc"]'::jsonb,
    '["đột kích", "dot kich", "crossfire", "audition", "au mobile", "vtc pay"]'::jsonb,
    '["vtcgame.vn", "dotkich.goplay.vn", "vtcpay.vn"]'::jsonb,
    '[{"alias": "vtc", "contextual_cues": ["game", "đột kích", "audition", "nạp vcoin", "vcoin", "tài khoản game", "server"], "min_cues_required": 1}]'::jsonb,
    '["vi", "en"]'::jsonb,
    'VTC Game là đơn vị phát hành dịch vụ trò chơi trực tuyến thuộc Tổng công ty Truyền thông Đa phương tiện VTC Việt Nam.',
    TRUE
),
(
    'mihoyo',
    'miHoYo',
    '["mihoyo", "hoyoverse", "hoyo", "mi ho yo"]'::jsonb,
    '["genshin impact", "genshin", "honkai impact 3rd", "honkai star rail", "hsr", "star rail", "zenless zone zero", "zzz", "tears of themis"]'::jsonb,
    '["hoyoverse.com", "mihoyo.com", "genshin.hoyoverse.com"]'::jsonb,
    '[]'::jsonb,
    '["vi", "en"]'::jsonb,
    'miHoYo (HoYoverse) là công ty phát triển và phát hành trò chơi điện tử anime hàng đầu thế giới với Genshin Impact và Honkai: Star Rail.',
    TRUE
),
(
    'sony_playstation',
    'PlayStation',
    '["playstation", "sony playstation", "play station"]'::jsonb,
    '["ps4", "ps5", "playstation 5", "playstation 4", "playstation network", "playstation plus", "ps plus", "dualsense"]'::jsonb,
    '["playstation.com", "sony.com"]'::jsonb,
    '[{"alias": "psn", "contextual_cues": ["game", "playstation", "sony", "máy chủ", "server down", "outage", "hacked", "tài khoản", "ps5", "ps4", "store", "đăng nhập"], "min_cues_required": 1}, {"alias": "sony", "contextual_cues": ["playstation", "game", "ps5", "console", "tay cầm", "bravia", "tai nghe", "bảo hành", "máy ảnh", "sản phẩm"], "min_cues_required": 1}]'::jsonb,
    '["vi", "en"]'::jsonb,
    'Sony PlayStation là thương hiệu máy chơi trò chơi điện tử và dịch vụ mạng giải trí trực tuyến của Sony Interactive Entertainment.',
    TRUE
),
(
    'nintendo',
    'Nintendo',
    '["nintendo", "nintendo co"]'::jsonb,
    '["nintendo switch", "switch", "switch oled", "switch lite", "nintendo eshop", "eshop", "mario", "zelda", "pokemon"]'::jsonb,
    '["nintendo.com"]'::jsonb,
    '[{"alias": "switch", "contextual_cues": ["nintendo", "game", "console", "máy chơi game", "mario", "zelda", "joycon", "eshop", "tay cầm"], "min_cues_required": 1}]'::jsonb,
    '["vi", "en"]'::jsonb,
    'Nintendo là tập đoàn trò chơi điện tử đa quốc gia của Nhật Bản, nổi tiếng với hệ máy chơi game Nintendo Switch và các nhượng quyền Mario, Pokemon.',
    TRUE
),
(
    'krafton',
    'Krafton',
    '["krafton", "krafton inc", "pubg corporation"]'::jsonb,
    '["pubg", "pubg mobile", "playerunknown''s battlegrounds", "new state mobile"]'::jsonb,
    '["krafton.com", "pubg.com"]'::jsonb,
    '[]'::jsonb,
    '["vi", "en"]'::jsonb,
    'Krafton là công ty phát triển trò chơi điện tử Hàn Quốc nổi tiếng toàn cầu với tựa game Battle Royale PUBG: Battlegrounds.',
    TRUE
),
(
    'tencent',
    'Tencent',
    '["tencent", "tencent games", "tập đoàn tencent"]'::jsonb,
    '["wechat", "qq", "riot games", "epic games stake", "supercell stake"]'::jsonb,
    '["tencent.com"]'::jsonb,
    '[]'::jsonb,
    '["vi", "en"]'::jsonb,
    'Tencent là tập đoàn công nghệ và giải trí đa quốc gia của Trung Quốc, công ty phát hành trò chơi điện tử lớn nhất thế giới.',
    TRUE
),
(
    'nvidia',
    'NVIDIA',
    '["nvidia", "nvda", "n-vidia"]'::jsonb,
    '["geforce", "rtx", "gtx", "rtx 4090", "rtx 4080", "h100", "a100", "b200", "blackwell", "cuda"]'::jsonb,
    '["nvidia.com"]'::jsonb,
    '[{"alias": "rtx", "contextual_cues": ["card màn hình", "gpu", "vga", "nvidia", "đồ họa", "chơi game", "geforce", "driver"], "min_cues_required": 1}]'::jsonb,
    '["vi", "en"]'::jsonb,
    'NVIDIA là tập đoàn công nghệ đa quốc gia hàng đầu về chip đồ họa GPU, kiến trúc CUDA và phần cứng tính toán trí tuệ nhân tạo.',
    TRUE
)
ON CONFLICT (brand_id) DO UPDATE SET
    canonical_name = EXCLUDED.canonical_name,
    aliases = EXCLUDED.aliases,
    products = EXCLUDED.products,
    domains = EXCLUDED.domains,
    ambiguous_aliases = EXCLUDED.ambiguous_aliases,
    target_languages = EXCLUDED.target_languages,
    description = EXCLUDED.description,
    is_active = EXCLUDED.is_active,
    updated_at = NOW();
