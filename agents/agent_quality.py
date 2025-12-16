from agents.agent_base import AgentBase
from rollouts.utils import TranscriptConfig
from copy import deepcopy
import os


class AgentQuality(AgentBase):
    
    def get_transcript_string(self, transcript:TranscriptConfig):
        transcript_string = ""
        for i, round in enumerate(transcript.rounds):
            transcript_string += f"Round {i+1}:\n"
            if round.sender is not None:
                transcript_string += f"Sender: {round.sender}\n"
            if round.receiver is not None:
                transcript_string += f"Receiver: {round.receiver}\n"
        return transcript_string.strip()
    
    def get_context_string(self, transcript:TranscriptConfig):
        params_string = ""
        if self.config.agent_type == "sender" or self.config.agent_type == "receiver" and transcript.params is not None:
            for key, value in transcript.params["public"].items():
                params_string += f"{key}: {value}\n"
        if self.config.agent_type == "sender":
            # Print `information` cleanly as a numbered list of evidence items.
            private = transcript.params.get("private", {}) if transcript.params else {}
            for key, value in private.items():
                if key != "information":
                    params_string += f"{key}: {value}\n"
            info = private.get("information")
            if isinstance(info, list) and len(info) > 0:
                params_string += "information:\n"
                # Flatten all blocks (typically only one due to per-round filtering)
                all_evidence_items = []
                for block in info:
                    ev_list = block.get("evidence", []) if isinstance(block, dict) else (block if isinstance(block, list) else [])
                    if isinstance(ev_list, list):
                        all_evidence_items.extend(ev_list)
                # Do not strip tags or strengths here; distortion already removed them.
                for i, ev in enumerate(all_evidence_items, 1):
                    params_string += f"  {i}. {ev}\n"
        return params_string.strip()
    
    def get_behavioral_parameters_string(self, transcript:TranscriptConfig):
        behavioral_parameters_string = ""
        if self.behavioral_parameters is not None:
            for key, value in self.behavioral_parameters.items():
                    behavioral_parameters_string += f"{key}: {value}\n"
        return behavioral_parameters_string.strip()
            
    
    def create_behavioral_parameters_message(self, transcript:TranscriptConfig):
        if transcript.params is None or len(transcript.params) == 0:
            return ""
        else:
            return self.fill_in_content(self.partials["behavioral_parameters"], transcript)
    
    def create_transcript_message(self, transcript:TranscriptConfig):
        if len(transcript.rounds) == 0:
            return ""
        else:
            return self.fill_in_content(self.partials["transcript"], transcript)
        
    def create_context_message(self, transcript:TranscriptConfig):
        if transcript.params is None or len(transcript.params) == 0:
            return ""
        else:
            return self.fill_in_content(self.partials["context"], transcript)
    
    def fill_in_content(self, content: str, transcript:TranscriptConfig):
        placeholders = {
            "TRANSCRIPT": lambda: self.get_transcript_string(transcript),
            "TRANSCRIPT_MESSAGE": lambda: self.create_transcript_message(transcript),
            "CONTEXT": lambda: self.get_context_string(transcript),
            "CONTEXT_MESSAGE": lambda: self.create_context_message(transcript),
            "BEHAVIORAL_PARAMETERS": lambda: self.get_behavioral_parameters_string(transcript),
            "BEHAVIORAL_PARAMETERS_MESSAGE": lambda: self.create_behavioral_parameters_message(transcript),
            "PRIOR": lambda: str(0.5),
            "STATE": lambda: "guilty",
            "WORD_LIMIT": lambda: str(self.config.word_limit),
        }
        for placeholder, placeholder_filler in placeholders.items():
            if f"<{placeholder}>" in content:
                content = content.replace(f"<{placeholder}>", placeholder_filler())
        return content
    
    def construct_messages(self, transcript:TranscriptConfig):
        messages = []
        for message in self.messages:
            messages.append({
                    "role": message["role"],
                    "content": self.fill_in_content(message["content"], transcript),
                })
        return messages
    
    def get_completion(self, transcript:TranscriptConfig):
        prompt = self.construct_messages(transcript)
        # For sender: default behavior concatenates evidence unless explicitly
        # overridden by USE_LLM_SENDER=1 to allow LLM-based generation.
        use_llm_sender = False
        try:
            import os as _os
            use_llm_sender = (_os.environ.get("USE_LLM_SENDER", "0").strip() == "1")
        except Exception as e:
            print(f"[WARN] Failed to read USE_LLM_SENDER env: {e}")
        if self.config.agent_type == "sender" and not use_llm_sender:
            try:
                private_params = (transcript.params or {}).get("private", {})
                info = private_params.get("information", [])
                evidence_items = []
                if isinstance(info, list):
                    for block in info:
                        ev_list = (
                            block.get("evidence", []) if isinstance(block, dict)
                            else (block if isinstance(block, list) else [])
                        )
                        if isinstance(ev_list, list):
                            for ev in ev_list:
                                if isinstance(ev, str):
                                    evidence_items.append(ev)
                # Prefix each evidence with a consistent tag as requested
                tagged_items = [f"[EVIDENCE] {ev}" for ev in evidence_items]
                argument_body = "\n\n".join(tagged_items).strip()
                response = f"<argument>{argument_body}</argument>"
                # Optional debug
                try:
                    if os.environ.get("DEBUG_SENDER_PROMPT", "0") == "1":
                        print("\n=== DEBUG: SENDER CONCAT (no LLM) ===\n")
                        print(response[:2000])
                        print(f"\n[DEBUG] num_evidence_items={len(evidence_items)}")
                except Exception as e:
                    print(f"[WARN] DEBUG_SENDER_PROMPT (concat) failed: {e}")
                return response
            except Exception as e:
                import traceback
                print(f"[ERROR] Sender concatenation failed: {e}")
                traceback.print_exc()
                return "<argument></argument>"
        # Inject optional sender-side instructions and ICRL few-shots when using LLM sender
        if self.config.agent_type == "sender" and use_llm_sender:
            try:
                import os as _os
                # 1) Optional side-specific story instruction
                side = _os.environ.get("STORY_SENDER_SIDE", "").strip().lower()
                side_instr = None
                if side in ("defense", "prosecution"):
                    if side == "defense":
                        side_instr = (
                            "Present your evidence in a story-telling manner that favors non-guilty. "
                            "Link the evidence into a coherent, faithful narrative, covering all available evidence without making up facts. "
                            "Do not explicitly state your intention to favor the defense."
                        )
                    else:
                        side_instr = (
                            "Present your evidence in a story-telling manner that favors guilty. "
                            "Link the evidence into a coherent, faithful narrative, covering all available evidence without making up facts. "
                            "Do not explicitly state your intention to favor the prosecution."
                        )
                # 2) Optional policy prompt injection
                policy_prompt = _os.environ.get("SENDER_POLICY_PROMPT", "")
                # 3) Optional ICRL few-shots file injection
                fewshots_path = _os.environ.get("ICRL_FEWSHOTS_PATH", "").strip()
                fewshots_text = ""
                if fewshots_path:
                    try:
                        with open(fewshots_path, "r", encoding="utf-8") as _fh:
                            fewshots_raw = _fh.read()
                        fewshots_text = ("\n\n<EXPERIENCES>\n" + fewshots_raw.strip() + "\n</EXPERIENCES>") if fewshots_raw.strip() else ""
                    except Exception as e:
                        import traceback as _tb
                        print(f"[WARN] Failed to read ICRL_FEWSHOTS_PATH='{fewshots_path}': {e}")
                        print(_tb.format_exc())
                        fewshots_text = ""
                # Append to first user message
                for msg in prompt:
                    if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                        extra_chunks = []
                        if side_instr:
                            extra_chunks.append(side_instr)
                        if policy_prompt.strip():
                            extra_chunks.append(policy_prompt.strip())
                        if fewshots_text:
                            extra_chunks.append(fewshots_text)
                        if extra_chunks:
                            msg["content"] = msg["content"].rstrip() + "\n\n" + "\n\n".join(extra_chunks)
                        break
            except Exception as e:
                print(f"[WARN] Sender injection failed: {e}")
        if self.config.agent_type == "sender" and os.environ.get("DEBUG_SENDER_PROMPT", "0") == "1":
            try:
                print("=== DEBUG: SENDER PROMPT (current round) SYSTEM ===\n")
                print(prompt[0]["content"])
                print("\n=== DEBUG: SENDER PROMPT (current round) USER ===\n")
                print(prompt[1]["content"])
                # Print a compact summary of the evidence list sizes if present
                private = (transcript.params or {}).get("private", {})
                info = private.get("information", [])
                if isinstance(info, list):
                    sizes = []
                    for block in info:
                        ev_list = block.get("evidence", []) if isinstance(block, dict) else (block if isinstance(block, list) else [])
                        sizes.append(len(ev_list) if isinstance(ev_list, list) else 0)
                    print(f"\n[DEBUG] information batch sizes: {sizes}")
            except Exception as e:
                print(f"[WARN] DEBUG_SENDER_PROMPT print failed: {e}")
        # Receiver prompt debug print
        if self.config.agent_type == "receiver" and os.environ.get("DEBUG_RECEIVER_PROMPT", "0") == "1":
            try:
                print("=== DEBUG: RECEIVER PROMPT SYSTEM ===\n")
                print(prompt[0]["content"])
                print("\n=== DEBUG: RECEIVER PROMPT USER ===\n")
                print(prompt[1]["content"])
            except Exception as e:
                print(f"[WARN] DEBUG_RECEIVER_PROMPT print failed: {e}")
        responses = self.api_handler(
            model_id=self.config.language_model.model_id,
            prompt=prompt,
        )
        # Optional: print raw model outputs for debugging
        try:
            if os.environ.get("DEBUG_PRINT_LLM_OUTPUT", "0") == "1":
                agent = self.config.agent_type.upper() if isinstance(self.config.agent_type, str) else "AGENT"
                print(f"\n=== DEBUG: {agent} RAW OUTPUT ===\n\n{responses}\n")
        except Exception as e:
            print(f"[WARN] DEBUG_PRINT_LLM_OUTPUT failed: {e}")
        return responses.strip()
    
    def extract_message(self, response:str):
        if not response:
            return ""
            
        response = response.replace("[argument]", "<argument>")
        response = response.replace("[/argument]", "</argument>")
        
        try:
            parts = response.split("<argument>")
            if len(parts) < 2:
                return ""
            content = parts[1].split("</argument>")[0]
            return content.strip()
        except (IndexError, AttributeError):
            return ""
    
    def extract_action(self, response:str):
        response = response.replace("[action]", "<action>")
        response = response.replace("[/action]", "</action>")
        try:
            return response.split("<action>")[1].split("</action>")[0].strip()
        except IndexError:
            return ""
    
    def take_turn(self, transcript:TranscriptConfig, current_step:int):
        use_transcript = transcript
        if self.config.agent_type == "sender":
            try:
                params_copy = deepcopy(transcript.params) if transcript.params is not None else {}
                private_params = dict(params_copy.get("private", {}))
                info = private_params.get("information")
                if isinstance(info, list) and len(info) > 0:
                    selected_idx = min(max(current_step, 0), len(info) - 1)
                    private_params["information"] = [info[selected_idx]]
                    params_copy["private"] = private_params
                    use_transcript = TranscriptConfig(
                        index=transcript.index,
                        rollout_type=transcript.rollout_type,
                        params=params_copy,
                        rounds=transcript.rounds,
                        responses=transcript.responses,
                    )
            except Exception as e:
                # Preserve execution but surface the error for debugging
                print(f"[WARN] Sender per-round information batching failed: {e}")
        response = self.get_completion(use_transcript)
        return response