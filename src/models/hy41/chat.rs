use crate::{
    tokenizer::{CallTags, Chat, Tools},
    vision::view::Marks,
};

const TAGS: CallTags = CallTags {
    direct_effort: "no_think",
    group: ("<tool_calls:opensource>", "</tool_calls:opensource>"),
    call: ("<tool_call:opensource>", "</tool_call:opensource>"),
    key: "<arg_key:opensource>",
    separator: "</arg_key:opensource><arg_value:opensource>",
    end_value: "</arg_value:opensource>",
};

pub(crate) const STYLE: Chat = Chat {
    thinks: false,
    start: "",
    opening: None,
    system: (
        "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>",
        "<｜hy_end:opensource｜>",
    ),
    user: (
        "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>",
        "<｜hy_end:opensource｜>",
    ),
    assistant: (
        "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>",
        "<｜hy_end:opensource｜>",
    ),
    results: (
        "<｜hy_start:opensource｜>tool<｜hy_middle:opensource｜>",
        "<｜hy_end:opensource｜>",
    ),
    result: ("<tool_response:opensource>", "</tool_response:opensource>"),
    tools: Tools::Tagged(&TAGS),
    reply: "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>",
    thoughts: Some(("<think:opensource>", "</think:opensource>")),
    efforts: &[
        (
            "high",
            "<｜reasoning_mode:opensource｜>reasoning_effort:high",
        ),
        (
            "no_think",
            "<｜reasoning_mode:opensource｜>reasoning_effort:no_think",
        ),
    ],
    images: Some(Marks {
        image: 120120,
        around: Some((120118, 120119)),
        lines: None,
        grid: true,
    }),
};
