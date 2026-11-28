"""Small, stable overrides for the Streamlit storefront."""

STYLES = """
<style>
[data-testid="stSidebar"] { background: #3E2723; color: #FAF6EF; }
[data-testid="stSidebar"] button {
  color: #3E2723; background: #FAF6EF; border: 1px solid #D4A373;
}
[data-testid="stChatMessage"] {
  border-radius: 1rem; border: 1px solid #D4A373; background: #FAF6EF;
  padding: .65rem .8rem; color: #3E2723;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: #EDE0D4; border-color: #D4A373;
}
[data-testid="stText"] { white-space: pre-wrap; overflow-wrap: anywhere; }
[data-testid="stChatInput"] textarea { caret-color: #3E2723; }
[data-testid="stChatInput"] textarea::selection { background: #EDE0D4; color: #3E2723; }
[data-testid="stChatMessage"] a { color: #795548; overflow-wrap: anywhere; white-space: normal; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #3E2723; opacity: 1; }
[class*="st-key-upload-"] { max-width: 20rem; }
[class*="st-key-card-"] {
  background: #EDE0D4; border-radius: .85rem;
}
[class*="st-key-card-"] [data-testid="stImage"] img {
  height: 6.5rem; width: 100%; max-width: 100%; object-fit: contain;
  background: #FAF6EF; border-radius: .6rem;
}
[class*="st-key-card-"] [data-testid="stVerticalBlock"] { gap: .35rem; }
@media (max-width: 640px) {
  [data-testid="stChatMessage"] [data-testid="stHorizontalBlock"] {
    flex-wrap: wrap;
  }
  [data-testid="stChatMessage"] [data-testid="stColumn"] {
    flex: 1 1 100%; min-width: 0;
  }
}
</style>
"""
