"""
This file runs the model and collects the hidden states after each component at each layer.
"""
import functools
import gc
from typing import List
import psutil
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from models_config import get_model_config

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class InnerStatesUsingWrapper():

    def __init__(self, MODEL_NAME):
        self.MODEL_NAME = MODEL_NAME
        # attn_implementation="eager" is required to get attention outputs
        # (sdpa/flash_attention don't support output_attentions=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, 
            attn_implementation="eager"
        ).to(device)
        self.model.eval()

        model_creator = get_model_config()
        self.model_condig = model_creator.model_config(MODEL_NAME, self.model)

        self.tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
            print(f"Setting pad_token to eos_token: {self.tok.pad_token}")

    def compute_lookback_ratio_via_generate(self, prompt: str, max_new_tokens: int = 64,
                                            do_sample: bool = False, temperature: float = 1.0,
                                            extra_prompt_suffix: str = "answer:"):
        """
        Compute lookback ratio by collecting attention during generate step, 
        identical to the Lookback Lens paper/code.
        
        Args:
            prompt: Input prompt (e.g., "question: ...?\ncontext: ...\nanswer:")
            max_new_tokens: Maximum number of tokens to generate
            do_sample: Whether to use sampling
            temperature: Sampling temperature
            extra_prompt_suffix: Response prompt suffix to exclude from context (e.g., "answer:")
                                 Original Lookback Lens uses "#Answer#:" or "#Summary#:"
        
        Returns:
            v_bar: (num_layers * num_heads,) numpy array - averaged lookback ratio vector
                   Paper's v̄ = mean over all generated tokens of [LR^{1,1}, LR^{1,2}, ..., LR^{L,H}]
        """
        # 1) Tokenize
        input_ids = self.tok.encode(prompt, return_tensors='pt').to(device)
        
        # Same as original Lookback Lens: calculate extra_prompt_length
        # Response start prompt (e.g., "\nanswer:") is not part of context, so exclude it
        if extra_prompt_suffix:
            # Handle based on BOS token presence (Qwen has no BOS, LLaMA has BOS)
            suffix_tokens = self.tok.encode("\n" + extra_prompt_suffix)
            if self.tok.bos_token_id is not None and len(suffix_tokens) > 0 and suffix_tokens[0] == self.tok.bos_token_id:
                extra_prompt_length = len(suffix_tokens) - 1  # Exclude BOS
            else:
                extra_prompt_length = len(suffix_tokens)  # Keep as-is if no BOS
        else:
            extra_prompt_length = 0

        # 2) Request attentions during generate
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_length=input_ids.shape[1] + max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                output_attentions=True,
                return_dict_in_generate=True,
                use_cache=False,
                pad_token_id=self.tok.eos_token_id,
            )

        attentions = outputs.attentions  # List[length = new_token_length], each: Tuple[num_layers]
        if attentions is None or len(attentions) == 0:
            return None

        new_token_length = len(attentions)
        num_layers = len(attentions[0])
        num_heads = attentions[0][0].shape[1]

        # ★ Same as original Lookback Lens: calculate context_length
        # attentions[0][0].shape[-1] = total sequence length when generating first new token
        # Subtract extra_prompt_length to exclude "\nanswer:" portion from context
        context_length = attentions[0][0].shape[-1] - extra_prompt_length

        lookback_ratio = torch.zeros((num_layers, num_heads, new_token_length))

        # 3) Calculate lookback ratio (exactly matching paper's formula)
        # LR^{l,h}_t = A^{l,h}_t(context) / (A^{l,h}_t(context) + A^{l,h}_t(new))
        # A^{l,h}_t(context) = (1/N) * sum of attention weights on context tokens
        # A^{l,h}_t(new) = (1/(t-1)) * sum of attention weights on new tokens
        for i in range(new_token_length):  # i: generated token index (= t-1 in paper notation)
            for l in range(num_layers):
                # attentions[i][l] shape: (batch, num_heads, 1, seq_len)
                # [0, :, -1, :] = attention weights for all heads of the last query token
                attn_on_context = attentions[i][l][0, :, -1, :context_length].mean(-1)
                attn_on_new_tokens = attentions[i][l][0, :, -1, context_length:].mean(-1)
                lookback_ratio[l, :, i] = attn_on_context / (attn_on_context + attn_on_new_tokens + 1e-10)

        # 4) Calculate paper's v̄: average LR vector over all generated tokens
        # lookback_ratio shape: (num_layers, num_heads, new_token_length)
        # .mean(dim=-1) → (num_layers, num_heads)
        # .flatten() → (num_layers * num_heads,) = v̄
        v_bar = lookback_ratio.mean(dim=-1).flatten().cpu().numpy()  # (L*H,)
        return v_bar

    def generate_interactive(self, prompt: str, paraphraze_prompt: str, states_to_collect=None):
        """
        get the hidden states of the model using the prompt and the paraphraze_prompt
        """
        assert len(paraphraze_prompt) >= len(prompt), f"{len(paraphraze_prompt)=} {len(prompt)=}"
        mlp_all_layers_stats = []
        attention_all_layers_stats = []
        # run without context
        without_context_states = self.run_model([prompt], self.model, states_to_collect=states_to_collect)
        # run with context
        with_context_states = self.run_model([paraphraze_prompt], self.model, states_to_collect=states_to_collect)

        if "mlp_norm" in without_context_states:
            mlp_all_layers_stats.append((without_context_states["mlp_norm"], "without context"))
        if "attention_norm" in without_context_states:
            attention_all_layers_stats.append((without_context_states["attention_norm"], "without context"))

        if "mlp_norm" in with_context_states:
            mlp_all_layers_stats.append((with_context_states["mlp_norm"], "with context"))
        if "attention_norm" in with_context_states:
            attention_all_layers_stats.append((with_context_states["attention_norm"], "with context"))

        last_token_mlp_vector = with_context_states.get("last_token_mlp")
        last_token_attention_vector = with_context_states.get("last_token_attention")
        heads_vectores = with_context_states.get("heads_outputs")
        last_token_residual_stream = with_context_states.get("last_token_residual")
        last_layer_representation = with_context_states.get("last_layer_representation")
        lookback_ratio = with_context_states.get("lookback_ratio")

        return mlp_all_layers_stats, attention_all_layers_stats, last_token_mlp_vector, last_token_attention_vector, heads_vectores, last_token_residual_stream, last_layer_representation, lookback_ratio

    def rgetattr(self, obj, attr, *args):
        def _getattr(obj, attr):
            return getattr(obj, attr, *args)

        return functools.reduce(_getattr, [obj] + attr.split('.'))

    # a safe way to set attribute of an object
    def rsetattr(self, obj, attr, val):
        pre, _, post = attr.rpartition('.')
        return setattr(self.rgetattr(obj, pre) if pre else obj, post, val)

    def wrap_model(self, model,
                   layers_to_check: List[str],
                   max_len=1000):

        hs_collector = {}
        handles = []

        for layer_idx in range(self.model_condig["num_hidden_layers"]):
            for layer_type in layers_to_check:
                list_inputs = []
                list_outputs = []

                layer_with_idx = f'{layer_idx}{layer_type}'
                inside_name = f"{self.model_condig['start_layer_prefex']}{layer_with_idx}"
                layer_pointer = self.rgetattr(model, inside_name)

                handel = layer_pointer.register_forward_hook(self.extract_hs_include_prefix(list_inputs=list_inputs,
                                                                                            list_outputs=list_outputs,
                                                                                            info=layer_with_idx,
                                                                                            ))
                handles.append(handel)

                if layer_idx not in hs_collector:
                    hs_collector[layer_idx] = {}
                layer_key = layer_type.strip('.')
                # first time seeing this layer
                if layer_key not in hs_collector[layer_idx]:
                    hs_collector[layer_idx][layer_key] = {}

                hs_collector[layer_idx][layer_key]['input'] = list_inputs
                hs_collector[layer_idx][layer_key]['output'] = list_outputs
        del list_inputs, list_outputs, layer_pointer

        return hs_collector, handles

    def model_wrap_remove_hooks(self, model, handels_to_remove: List[torch.utils.hooks.RemovableHandle]):
        """
        remove hooks from model
        :param model:
        :param handels_to_remove:
        :return:
        """
        for handel in handels_to_remove:
            handel.remove()

    def extract_hs_include_prefix(self, list_inputs, list_outputs, info=''):
        def save_list_tokens(list_tokens, outorin):
            last_tokens = outorin[0].clone().detach().squeeze().cpu()
            while len(last_tokens.shape) > 2:
                last_tokens = last_tokens[0]
            for last_token in last_tokens:
                last_token = last_token.squeeze()
                list_tokens.append(last_token)

        def hook(module, input, output):
            assert info != self.last_hook_place, f"the same hook was called twice {info=} {self.last_hook_place=}"
            self.last_hook_place = info
            if list_inputs is not None and len(input) > 0:
                save_list_tokens(list_tokens=list_inputs, outorin=input)

            if list_outputs is not None and len(output) > 0:

                save_list_tokens(list_tokens=list_outputs, outorin=output)
            else:
                print(f"output is empty for {info=}")

        return hook

    def test_model_mlp_and_attention(self, model: AutoModelForCausalLM, prompts: List[str]):
        """
        collect the hidden states after each of those layers (modules) using the prompts
        :param model:
        :param prompts:
        :return: hidden states after each of those layers (modules)
        """
        model.requires_grad_(False)
        self.last_hook_place = ""
        # collect the hidden states before and after each of those layers (modules)
        hs_collector, handles = self.wrap_model(model, layers_to_check=
        ["." + self.model_condig["mlp_name"], "." + self.model_condig["attention_name"],
         "." + self.model_condig["attn_proj_name"], ""])
        encoded_line = self.tok.encode(prompts[0].rstrip(), return_tensors='pt').to(device)
        # print(f"{encoded_line=} {encoded_line.shape=}")
        with torch.no_grad():
            model(encoded_line, output_hidden_states=True, output_attentions=True, use_cache=False)
        torch.cuda.empty_cache()
        gc.collect()
        # remove hooks
        self.model_wrap_remove_hooks(model, handles)

        return hs_collector

    def get_mlp_and_attention_vectors(self, model, hs_collector):
        """
        get the residual, mlp and attention vectors for the last token
        :param model:
        :param hs_collector: the hidden states after each of the layers and inside the mlp and attention
        :return: mlp norm of all the layers using the last token, attention norm of all the layers using the last token,
        mlp vector of the last token, attention vector of the last token, residual stream vector of the last token
        """
        all_mlp_norm_mean = []
        all_attention_norm_mean = []
        last_token_mlp_vector = []
        last_token_attention_vector = []
        last_token_residual_stream_vector = []
        # collect the hidden states after mlp
        for layer, params in hs_collector.items():
            block_out = params[self.model_condig["mlp_name"]]["output"]
            norm_mean = torch.tensor([torch.linalg.vector_norm(v) for v in block_out])[-1]
            assert norm_mean == torch.linalg.vector_norm(block_out[-1])
            all_mlp_norm_mean.append(norm_mean.item())
            last_token_mlp_vector.append(block_out[-1].numpy())
        # collect the attention output vectors
        for layer, params in hs_collector.items():
            attention_out = params[self.model_condig["attention_name"]]["output"]
            attention_norm_mean = torch.tensor([torch.linalg.vector_norm(v) for v in attention_out])[-1]
            assert attention_norm_mean == torch.linalg.vector_norm(attention_out[-1])
            all_attention_norm_mean.append(attention_norm_mean.item())
            last_token_attention_vector.append(attention_out[-1].numpy())
        # collect the residual stream vectors
        for layer, params in hs_collector.items():
            residual_stream = params[""]["output"]
            residual_stream_norm_mean = torch.tensor([torch.linalg.vector_norm(v) for v in residual_stream])[-1]
            assert residual_stream_norm_mean == torch.linalg.vector_norm(residual_stream[-1])
            last_token_residual_stream_vector.append(residual_stream[-1].numpy())
        return np.array(all_mlp_norm_mean), np.array(all_attention_norm_mean), np.array(
            last_token_mlp_vector), np.array(last_token_attention_vector), np.array(last_token_residual_stream_vector)

    def attention_heads_no_projection(self, model, hs_collector):
        """
        get the attention heads for the last token without projection the heads. The size of the output is the size of the heads before projection (smaller than the hidden state)"""

        heads_outputs_for_all_the_layers_using_the_last_token = []
        dim_head = self.model_condig["hidden_size"] // self.model_condig["num_attention_heads"]
        row_idx = -1
        for layer_idx in range(self.model_condig["num_hidden_layers"]):
            layer_heads = []
            concated_heads_wihtout_projection = hs_collector[layer_idx][self.model_condig["attn_proj_name"]]['input'][
                row_idx]
            for head_idx in range(self.model_condig["num_attention_heads"]):
                assert dim_head * self.model_condig["num_attention_heads"] == self.model_condig["hidden_size"]
                head_output = concated_heads_wihtout_projection[dim_head * head_idx:dim_head * (
                        head_idx + 1)]
                head_output_projected = head_output
                layer_heads.append(np.array(head_output_projected))
            heads_outputs_for_all_the_layers_using_the_last_token.append(layer_heads)

        return np.array(heads_outputs_for_all_the_layers_using_the_last_token)

    def get_last_layer_representation(self, hs_collector):
        """
        Get the last layer representation for all tokens.
        This extracts the hidden state from the final transformer layer (L-th layer),
        which represents the model's final contextual embedding.
        
        Returns:
            last_layer_repr: numpy array of shape (sequence_length, hidden_size)
                            containing the hidden state for each token at the last layer
        """
        last_layer_idx = self.model_condig["num_hidden_layers"] - 1
        # Get the output of the last layer (residual stream after the last transformer block)
        last_layer_output = hs_collector[last_layer_idx][""]["output"]
        # Convert all tokens to numpy array
        last_layer_repr = np.array([token.numpy() for token in last_layer_output])
        return last_layer_repr

    def run_model(self, prompts: list[str], model: AutoModelForCausalLM, states_to_collect=None):
        """
        run the model and collect the hidden states after each of the components at each layer
        :param prompts: list of prompts
        :param model: the model to run
        :return: the hidden states after each of the components at each layer
        """
        default_states = {"mlp_norm", "attention_norm", "last_token_mlp", "last_token_attention",
                          "heads_outputs", "last_token_residual", "last_layer_representation", "lookback_ratio"}
        states = set(default_states if states_to_collect is None else states_to_collect)
        hs_collector = self.test_model_mlp_and_attention(model, prompts)
        results = {}

        need_vectors = {"mlp_norm", "attention_norm", "last_token_mlp", "last_token_attention", "last_token_residual"}
        if states.intersection(need_vectors):
            all_mlp_norm_mean, all_attention_norm_mean, last_token_mlp_vector, last_token_attention_vector, last_token_residual = self.get_mlp_and_attention_vectors(
                model, hs_collector)
            if "mlp_norm" in states:
                results["mlp_norm"] = np.array(all_mlp_norm_mean)
            if "attention_norm" in states:
                results["attention_norm"] = np.array(all_attention_norm_mean)
            if "last_token_mlp" in states:
                results["last_token_mlp"] = np.array(last_token_mlp_vector)
            if "last_token_attention" in states:
                results["last_token_attention"] = np.array(last_token_attention_vector)
            if "last_token_residual" in states:
                results["last_token_residual"] = np.array(last_token_residual)

        if "heads_outputs" in states:
            results["heads_outputs"] = self.attention_heads_no_projection(model, hs_collector)

        # Save Hidden States from the last layer (All tokens in the sequence)
        if "last_layer_representation" in states:
            results["last_layer_representation"] = self.get_last_layer_representation(hs_collector)

        # Lookback ratio (generation-based)
        if "lookback_ratio" in states:
            v_bar = self.compute_lookback_ratio_via_generate(prompts[0])
            results["lookback_ratio"] = v_bar

        return results

