//! The structure ACPMetaXml with the contents of meta/meta.xml.
//!
//! References: WUT header nn/acp/title.h for the order and size of the fields, and
//! https://wiiubrew.org/wiki/Meta.xml for the types of the elements.
//!
//! Assumption: an element that is missing leaves its field zero.
use super::content::element;

/// WUT_CHECK_SIZE(ACPMetaXml)
pub(super) const SIZE: usize = 0x3440;
const LANGUAGES: &str = "ja en fr de it es zhs ko nl pt ru zht";

enum Kind {
    /// Numbers with this many bytes.
    Number(usize),
    /// Texts with this much space.
    Text(usize),
    /// The same for each language.
    Texts(usize),
}
use Kind::*;

const LAYOUT: [(Kind, &str); 14] = [
    (
        Number(8),
        "title_id boss_id os_version app_size common_save_size account_save_size \
         common_boss_size account_boss_size join_game_mode_mask",
    ),
    (Number(4), "version"),
    (Text(32), "product_code content_platform"),
    (Text(8), "company_code"),
    (Text(32), "mastering_date"),
    (
        Number(4),
        "logo_type app_launch_type invisible_flag no_managed_flag no_event_log \
         no_icon_database launching_flag install_flag closing_msg title_version group_id \
         save_no_rollback bg_daemon_enable join_game_id olv_accesskey wood_tin e_manual \
         e_manual_version region pc_cero pc_esrb pc_bbfc pc_usk pc_pegi_gen pc_pegi_fin \
         pc_pegi_prt pc_pegi_bbfc pc_cob pc_grb pc_cgsrr pc_oflc pc_reserved0 pc_reserved1 \
         pc_reserved2 pc_reserved3 ext_dev_nunchaku ext_dev_classic ext_dev_urcc \
         ext_dev_board ext_dev_usb_keyboard ext_dev_etc",
    ),
    (Text(512), "ext_dev_etc_name"),
    (
        Number(4),
        "eula_version drc_use network_use online_account_use direct_boot reserved_flag0 \
         reserved_flag1 reserved_flag2 reserved_flag3 reserved_flag4 reserved_flag5 \
         reserved_flag6 reserved_flag7",
    ),
    (Texts(512), "longname"),
    (Texts(256), "shortname"),
    (Texts(256), "publisher"),
    (
        Number(4),
        "add_on_unique_id0 add_on_unique_id1 add_on_unique_id2 add_on_unique_id3 \
         add_on_unique_id4 add_on_unique_id5 add_on_unique_id6 add_on_unique_id7 \
         add_on_unique_id8 add_on_unique_id9 add_on_unique_id10 add_on_unique_id11 \
         add_on_unique_id12 add_on_unique_id13 add_on_unique_id14 add_on_unique_id15",
    ),
    (
        Number(4),
        "add_on_unique_id16 add_on_unique_id17 add_on_unique_id18 add_on_unique_id19 \
         add_on_unique_id20 add_on_unique_id21 add_on_unique_id22 add_on_unique_id23 \
         add_on_unique_id24 add_on_unique_id25 add_on_unique_id26 add_on_unique_id27",
    ),
    (
        Number(4),
        "add_on_unique_id28 add_on_unique_id29 add_on_unique_id30 add_on_unique_id31",
    ),
];

/// A number of the type its element names: hexadecimal or decimal digits.
pub(in super::super) fn number(xml: &str, name: &str) -> Option<u64> {
    let text = element(xml, name)?;
    let head = xml.split(&format!("<{name} ")).nth(1)?.split('>').next()?;
    if head.contains("hexBinary") {
        u64::from_str_radix(&text, 16).ok()
    } else {
        text.parse().ok()
    }
}

/// The structure for the text of a meta.xml.
pub(super) fn build(xml: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(SIZE);
    let text = |out: &mut Vec<u8>, name: &str, size: usize| {
        let end = out.len() + size;
        let text = element(xml, name).unwrap_or_default();
        // The text ends with a zero and at a whole character.
        let mut len = text.len().min(size - 1);
        while !text.is_char_boundary(len) {
            len -= 1;
        }
        out.extend(&text.as_bytes()[..len]);
        out.resize(end, 0);
    };
    for (kind, names) in LAYOUT {
        for name in names.split_whitespace() {
            match kind {
                Number(size) => {
                    let value = number(xml, name).unwrap_or_default();
                    out.extend(&value.to_be_bytes()[8 - size..]);
                }
                Text(size) => text(&mut out, name, size),
                Texts(size) => {
                    for language in LANGUAGES.split(' ') {
                        text(&mut out, &format!("{name}_{language}"), size);
                    }
                }
            }
        }
    }
    out.resize(SIZE, 0);
    out
}

#[test]
fn fields_have_their_places() {
    let xml = r#"<menu type="complex">
        <version type="unsignedInt" length="4">33</version>
        <title_id type="hexBinary" length="8">0005000010123400</title_id>
        <account_save_size type="hexBinary" length="8">0000000000180000</account_save_size>
        <olv_accesskey type="unsignedInt" length="4">1185713497</olv_accesskey>
        <mastering_date type="string" length="32"/>
        <pc_oflc type="unsignedInt" length="4">128</pc_oflc>
        <drc_use type="unsignedInt" length="4">1</drc_use>
        <longname_ja type="string" length="512">A &amp; B</longname_ja>
        <shortname_zht type="string" length="256">short</shortname_zht>
        <publisher_en type="string" length="256">Maker</publisher_en>
        <add_on_unique_id31 type="hexBinary" length="4">0000ABCD</add_on_unique_id31>
        </menu>"#;
    let data = build(xml);
    assert_eq!(data.len(), SIZE);
    let word = |at: usize| u32::from_be_bytes(data[at..at + 4].try_into().unwrap());
    // WUT_CHECK_OFFSET
    for (at, value) in [
        (0x04, 0x1012_3400),
        (0x2c, 0x18_0000),
        (0x48, 33),
        (0xec, 1_185_713_497),
        (0x12c, 128),
        (0x35c, 1),
        (0x338c + 31 * 4, 0xabcd),
    ] {
        assert_eq!(word(at), value, "{at:x}");
    }
    assert_eq!(&data[0x38c..0x392], b"A & B\0");
    assert_eq!(&data[0x268c..0x2692], b"short\0");
    assert_eq!(&data[0x288c..0x2892], b"Maker\0");
    assert_eq!(number(xml, "common_save_size"), None);
    let long = format!(
        "<company_code type=\"string\">{}</company_code>",
        "\u{e9}".repeat(9)
    );
    assert_eq!(
        &build(&long)[0x8c..0x94],
        "\u{e9}\u{e9}\u{e9}\0\0".as_bytes()
    );
}
