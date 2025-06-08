from dataclasses import dataclass


@dataclass
class StructuredChatTemplateSample:
    system_prompt: str
    user_prompt: str
    response: str


class ChatTemplateParsingError(Exception):
    """Raised when chat template parsing fails."""


def parse_llama2_chat_templatted_to_dict(
    interaction: str,
) -> StructuredChatTemplateSample:
    """Parse Llama2 chat template format into structured sample.

    Format expected:
    [INST] <<SYS>>
    {system prompt}
    <</SYS>>
    {user prompt} [/INST] {response}

    Raises:
        ChatTemplateParsingError: If unable to extract all required fields

    """
    sys_start = interaction.find("<<SYS>>")
    sys_end = interaction.find("<</SYS>>")
    if sys_start == -1 or sys_end == -1:
        msg = "Could not find system prompt markers"
        raise ChatTemplateParsingError(msg)
    if sys_start > sys_end:
        msg = "System prompt start marker found after end marker"
        raise ChatTemplateParsingError(msg)
    system_prompt = interaction[sys_start + 7 : sys_end].strip()

    inst_start = interaction.find("[INST]")
    inst_end = interaction.find("[/INST]")
    if inst_start == -1 or inst_end == -1:
        msg = "Could not find instruction markers"
        raise ChatTemplateParsingError(msg)
    if inst_start > inst_end:
        msg = "Instruction start marker found after end marker"
        raise ChatTemplateParsingError(msg)

    inst_parts = interaction.split("[/INST]")
    if len(inst_parts) != 2:  # noqa: PLR2004
        msg = "Could not split into prompt and response"
        raise ChatTemplateParsingError(msg)

    user_part = inst_parts[0].split("<</SYS>>")[-1].strip()
    user_prompt = user_part.replace("[INST]", "").strip()

    response = inst_parts[1].strip()

    return StructuredChatTemplateSample(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response=response,
    )
