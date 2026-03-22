from backend.conversation_engine import run_conversation

risk_level = 1   # example medium risk

conversation_score = run_conversation(risk_level)

print("\nConversation Risk Score:", conversation_score)