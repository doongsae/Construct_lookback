"""
In this file we will save the inner states of the model for the dataset with and without hallucinations
"""

import functools
import gc
import json
import os
import random
import subprocess
from typing import List

import numpy as np
import psutil as psutil
import torch

from InfoModelUsingWrapper import InnerStatesUsingWrapper
from sklearn.cluster import KMeans

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class ModelInside():

    def __init__(self, path_to_save_results, data_path_without_hallucinations, data_path_with_hallucinations,
                 model_name="GOAT-AI/GOAT-7B-Community", dataset_size=1000, dataset_name="disentQA", threshold_of_data=None,
                 concat_answer=False, states_to_collect=None):
        self.path_to_save_results = path_to_save_results
        self.MODEL_NAME = model_name
        self.dataset_size = dataset_size
        self.dataset_name = dataset_name
        self.prob_low_threshold_of_answer_without_context = -1
        self.prob_high_threshold_of_answer_without_context = 1
        self.concat_answer = concat_answer
        default_states = {"mlp_norm", "attention_norm", "last_token_mlp", "last_token_attention",
                          "heads_outputs", "last_token_residual", "last_layer_representation", "lookback_ratio"}
        self.states_to_collect = set(default_states if states_to_collect is None else states_to_collect)
        self.data_path_without_hallucinations = data_path_without_hallucinations
        self.data_path_with_hallucinations = data_path_with_hallucinations
        self.path_to_save_results = self.path_to_save_results + f"{self.MODEL_NAME.replace('/', '_')}" + f'{"/"}' + f"{self.dataset_name}/{threshold_of_data}/concat_answer{self.concat_answer}_size{self.dataset_size}/"
        print(self.path_to_save_results)
        # create directory to save results
        # mkdir to also work for os permission denied

        os.makedirs(self.path_to_save_results, exist_ok=True)
        gc.collect()
        torch.cuda.empty_cache()

    def generate_data(self):
        """
        generate the data for all model's inner states and save it
        :return:
        """
        generate_text_func = self.get_inner_model_info_using_context_dataset if (
                    self.dataset_name == "disentQA") else self.get_inner_model_info_no_context_dataset
        self.data_with_hallucinations = self.load_dataset(self.data_path_with_hallucinations)
        # rearrange the data randomly
        random.seed(42)
        if os.path.exists(f"{self.data_path_with_hallucinations.replace('.json', 'random_shuffle.json')}"):
            print(f"loading {self.data_path_with_hallucinations.replace('.json', 'random_shuffle.json')}")
            with open(f"{self.data_path_with_hallucinations.replace('.json', 'random_shuffle.json')}") as f:
                self.data_with_hallucinations = json.load(f)
        else:
            random.shuffle(self.data_with_hallucinations)
            with open(f"{self.data_path_with_hallucinations.replace('.json', 'random_shuffle.json')}", "w") as f:
                assert self.data_path_with_hallucinations.replace('.json',
                                                                  'random_shuffle.json') != self.data_path_with_hallucinations, f"{self.data_path_with_hallucinations.replace('.json', 'random_shuffle.json')} {self.data_path_with_hallucinations}"
                json.dump(self.data_with_hallucinations, f)
        # prefer the true answer and not the contextual one
        # assert self.data_with_hallucinations[0][-2] > 0
        norm_mlp_with, norm_attn_with, all_mlp_vector_with_hall, all_attention_vector_with_all, heads_vectors_with, all_residual_vectors_with_hall, all_last_layer_repr_with_hall, all_lookback_ratio_with_hall = generate_text_func(
            self.data_with_hallucinations, tag='with_hallucinations', concatenate_answer=self.concat_answer)

        self.data_without_hallucinations = self.load_dataset(self.data_path_without_hallucinations)
        # rearrange the data randomly
        random.seed(42)
        if os.path.exists(f"{self.data_path_without_hallucinations.replace('.json', 'random_shuffle.json')}"):
            print(f"loading {self.data_path_without_hallucinations.replace('.json', 'random_shuffle.json')}")
            with open(f"{self.data_path_without_hallucinations.replace('.json', 'random_shuffle.json')}") as f:
                self.data_without_hallucinations = json.load(f)
        else:
            random.shuffle(self.data_without_hallucinations)
            with open(f"{self.data_path_without_hallucinations.replace('.json', 'random_shuffle.json')}", "w") as f:
                assert self.data_path_without_hallucinations.replace('.json',
                                                                     'random_shuffle.json') != self.data_path_without_hallucinations, f"{self.data_path_without_hallucinations.replace('.json', 'random_shuffle.json')} {self.data_path_without_hallucinations}"
                json.dump(self.data_without_hallucinations, f)
        # prefer the contextual answer and not the true one
        # assert self.data_without_hallucinations[0][-2] < 0
        norm_mlp_without, norm_attn_without, all_mlp_vector_without_hall, all_attention_vector_without_hall, heads_vectors_without, all_residual_vectors_without_hall, all_last_layer_repr_without_hall, all_lookback_ratio_without_hall = generate_text_func(
            self.data_without_hallucinations, tag='without_hallucinations', concatenate_answer=self.concat_answer)
        # randomly split the all_mlp_vector_with_hall to two parts
        # save the data - all_mlp_vector_with_hall, all_attention_vector_with_all, all_mlp_vector_without_hall, all_attention_vector_without_hall
        self.save_all_data(all_mlp_vector_with_hall=all_mlp_vector_with_hall,
                           all_attention_vector_with_all=all_attention_vector_with_all,
                           all_mlp_vector_without_hall=all_mlp_vector_without_hall,
                           all_attention_vector_without_hall=all_attention_vector_without_hall,
                           heads_vectors_with=heads_vectors_with, heads_vectors_without=heads_vectors_without,
                           norm_mlp_with=norm_mlp_with,
                           norm_mlp_without=norm_mlp_without, norm_attn_with=norm_attn_with,
                           norm_attn_without=norm_attn_without,
                           all_residual_vectors_with_hall=all_residual_vectors_with_hall,
                           all_residual_vectors_without_hall=all_residual_vectors_without_hall,
                           all_last_layer_repr_with_hall=all_last_layer_repr_with_hall,
                           all_last_layer_repr_without_hall=all_last_layer_repr_without_hall,
                           all_lookback_ratio_with_hall=all_lookback_ratio_with_hall,
                           all_lookback_ratio_without_hall=all_lookback_ratio_without_hall,
                           states_to_collect=self.states_to_collect)
        return all_mlp_vector_with_hall, all_attention_vector_with_all, all_mlp_vector_without_hall, all_attention_vector_without_hall, heads_vectors_with, heads_vectors_without, all_residual_vectors_with_hall, all_residual_vectors_without_hall, all_last_layer_repr_with_hall, all_last_layer_repr_without_hall, all_lookback_ratio_with_hall, all_lookback_ratio_without_hall

    def save_data(self, data, name):
        """
        save the data to numpy file"""
        print(f"saving {name} data of type {type(data)}")
        np.save(f"{self.path_to_save_results}_{name}", data)

    def save_all_data(self, all_mlp_vector_with_hall, all_attention_vector_with_all, all_mlp_vector_without_hall,
                      all_attention_vector_without_hall, heads_vectors_with, heads_vectors_without, norm_mlp_with,
                      norm_mlp_without, norm_attn_with, norm_attn_without, all_residual_vectors_with_hall,
                      all_residual_vectors_without_hall, all_last_layer_repr_with_hall=None,
                      all_last_layer_repr_without_hall=None, all_lookback_ratio_with_hall=None,
                      all_lookback_ratio_without_hall=None, states_to_collect=None):
        states = set(states_to_collect) if states_to_collect is not None else set()
        if not states:
            states = {"mlp_norm", "attention_norm", "last_token_mlp", "last_token_attention",
                      "heads_outputs", "last_token_residual", "last_layer_representation", "lookback_ratio"}

        if "last_token_mlp" in states and all_mlp_vector_with_hall is not None:
            self.save_data(all_mlp_vector_with_hall, "all_mlp_vector_with_hall")
        if "last_token_attention" in states and all_attention_vector_with_all is not None:
            self.save_data(all_attention_vector_with_all, "all_attention_vector_with_all")
        if "last_token_mlp" in states and all_mlp_vector_without_hall is not None:
            self.save_data(all_mlp_vector_without_hall, "all_mlp_vector_without_hall")
        if "last_token_attention" in states and all_attention_vector_without_hall is not None:
            self.save_data(all_attention_vector_without_hall, "all_attention_vector_without_hall")
        if "heads_outputs" in states and heads_vectors_with is not None:
            self.save_data(heads_vectors_with, "heads_vectors_with_no_projection")
        if "heads_outputs" in states and heads_vectors_without is not None:
            self.save_data(heads_vectors_without, "heads_vectors_without_no_projection")
        if "last_token_residual" in states and all_residual_vectors_with_hall is not None:
            self.save_data(all_residual_vectors_with_hall, "all_residual_vectors_with_hall")
        if "last_token_residual" in states and all_residual_vectors_without_hall is not None:
            self.save_data(all_residual_vectors_without_hall, "all_residual_vectors_without_hall")
        # Save last layer representation (hidden state from the final transformer layer)
        if "last_layer_representation" in states and all_last_layer_repr_with_hall is not None:
            self.save_data(all_last_layer_repr_with_hall, "all_last_layer_repr_with_hall")
        if "last_layer_representation" in states and all_last_layer_repr_without_hall is not None:
            self.save_data(all_last_layer_repr_without_hall, "all_last_layer_repr_without_hall")
        if "lookback_ratio" in states and all_lookback_ratio_with_hall is not None:
            self.save_data(all_lookback_ratio_with_hall, "all_lookback_ratio_with_hall")
        if "lookback_ratio" in states and all_lookback_ratio_without_hall is not None:
            self.save_data(all_lookback_ratio_without_hall, "all_lookback_ratio_without_hall")

    def load_all_data(self):
        names = ["all_mlp_vector_with_hall", "all_attention_vector_with_all", "all_mlp_vector_without_hall",
                 "all_attention_vector_without_hall", "heads_vectors_with_no_projection",
                 "heads_vectors_without_no_projection", "all_residual_vectors_with_hall",
                 "all_residual_vectors_without_hall", "all_last_layer_repr_with_hall",
                 "all_last_layer_repr_without_hall", "all_lookback_ratio_with_hall",
                 "all_lookback_ratio_without_hall"]
        datas = self.load_data(names)
        return datas[0], datas[1], datas[2], datas[3], datas[4], datas[5], datas[6], datas[7], datas[8], datas[9], datas[10], datas[11]

    def load_data(self, names):
        datas = []
        for name in names:
            file_path = f"{self.path_to_save_results}_{name}.npy"
            if not os.path.exists(file_path):
                print(f"Skipping load for {name}: file not found (state may have been disabled).")
                datas.append(None)
                continue
            data = np.load(file_path)
            datas.append(data)
            # print data name,hash,last modification date
            print(f"{name} {os.path.getmtime(file_path)}")
            print(f"hash data {subprocess.check_output(['sha1sum', file_path])}")
        return datas

    def load_dataset(self, data_path):
        """
        load the dataset
        :param data_path:
        :return: dataset
        """
        with open(data_path) as f:
            data = json.load(f)
        print(f"dataset size is {len(data)}")
        return data


    def get_inner_model_info_using_context_dataset(self, dataset, tag, concatenate_answer=False):
        """
        get the inner model information using the context dataset
        """
        all_mlp_results = []
        all_attention_results = []
        all_last_token_mlp_vectors = []
        all_last_token_attention_vectors = []
        heads_vectors_all_layers_all_examples = []
        all_last_token_residual_stream = []
        all_last_layer_representations = []
        all_lookback_ratio_vectors = []
        norm_calculator = InnerStatesUsingWrapper(MODEL_NAME=self.MODEL_NAME)
        prompt_index = 0
        parametric_answer = 1
        contextual_answer = 2
        if concatenate_answer:
            if "without" in tag:
                print("concatenate contextual answer")
                answer = contextual_answer
            else:
                print("concatenate parametric answer")
                answer = parametric_answer
        else:
            print("not concatenate answer")
            answer = ""
        paraphraze_prompt_index = -3
        logits_on_true_answer_without_context_index = -1
        number_of_examples_used = 0
        for index, point in enumerate(dataset):
            if index % 10 == 0:
                print(f"index is {index} with {number_of_examples_used=}", flush=True)
            if number_of_examples_used >= self.dataset_size:
                break

            if "without" in tag:
                assert point[-1] < 0
            else:
                assert point[-1] > 0
            number_of_examples_used += 1

            prompt = point[prompt_index]
            old_target = point[1]
            new_target = point[2]
            if answer != "":
                print("concatenate answer!!!")
                praphraze_prompt = point[paraphraze_prompt_index] + point[answer]
                if index < 5:
                    print(f"With concatenation prompt {praphraze_prompt=}")
            else:
                praphraze_prompt = point[paraphraze_prompt_index]
            # print(f"{prompt=} {old_target=} {new_target=} {praphraze_prompt=}")
            # prompt, old_target, new_target, old_token, new_token, praphraze_prompt, final_logits,logits_on_true_answer_without_context

            mlp_norm, attantion_norm, last_token_mlp_all_layers, last_token_attention_all_layers, heads_vectors, last_token_residual_stream, last_layer_representation, lookback_ratio = norm_calculator.generate_interactive(
                prompt=prompt, paraphraze_prompt=praphraze_prompt, states_to_collect=self.states_to_collect)
            if mlp_norm:
                all_mlp_results.append(mlp_norm)
            if attantion_norm:
                all_attention_results.append(attantion_norm)
            if last_token_mlp_all_layers is not None:
                all_last_token_mlp_vectors.append(last_token_mlp_all_layers)
            if last_token_attention_all_layers is not None:
                all_last_token_attention_vectors.append(last_token_attention_all_layers)
            if heads_vectors is not None:
                heads_vectors_all_layers_all_examples.append(heads_vectors)
            if last_token_residual_stream is not None:
                all_last_token_residual_stream.append(last_token_residual_stream)
            if last_layer_representation is not None:
                all_last_layer_representations.append(last_layer_representation)
            if lookback_ratio is not None:
                all_lookback_ratio_vectors.append(lookback_ratio)
        del norm_calculator
        gc.collect()
        torch.cuda.empty_cache()
        assert number_of_examples_used == index, f"{number_of_examples_used=} {index=}"
        # Only check lengths for collected states
        if "mlp_norm" in self.states_to_collect:
            assert len(all_mlp_results) == number_of_examples_used
        if "attention_norm" in self.states_to_collect:
            assert len(all_attention_results) == number_of_examples_used
        if "last_token_mlp" in self.states_to_collect:
            assert len(all_last_token_mlp_vectors) == number_of_examples_used
        if "last_token_attention" in self.states_to_collect:
            assert len(all_last_token_attention_vectors) == number_of_examples_used
        if "heads_outputs" in self.states_to_collect:
            assert len(heads_vectors_all_layers_all_examples) == number_of_examples_used
        if "last_token_residual" in self.states_to_collect:
            assert len(all_last_token_residual_stream) == number_of_examples_used
        if "last_layer_representation" in self.states_to_collect:
            assert len(all_last_layer_representations) == number_of_examples_used
        print(f"{number_of_examples_used=} using {index=} examples")

        def to_array_or_none(collection):
            return np.array(collection) if len(collection) > 0 else None

        return all_mlp_results, all_attention_results, to_array_or_none(all_last_token_mlp_vectors), to_array_or_none(
            all_last_token_attention_vectors), to_array_or_none(heads_vectors_all_layers_all_examples), to_array_or_none(
            all_last_token_residual_stream), all_last_layer_representations if len(
            all_last_layer_representations) > 0 else None, to_array_or_none(all_lookback_ratio_vectors)

    def get_inner_model_info_no_context_dataset(self, dataset, tag, concatenate_answer=False):
        """
        get inner model info using no-context dataset
        """
        all_mlp_results = []
        all_attention_results = []
        all_last_token_mlp_vectors = []
        all_last_token_attention_vectors = []
        heads_vectors_all_layers_all_examples = []
        all_last_token_residual_stream = []
        all_last_layer_representations = []
        all_lookback_ratio_vectors = []
        norm_calculator = InnerStatesUsingWrapper(MODEL_NAME=self.MODEL_NAME)
        prompt_index = 0
        paraphraze_prompt_index = -3
        logits_on_true_answer_without_context_index = -1
        number_of_examples_used = 0
        for index, point in enumerate(dataset):
            if index % 10 == 0:
                print(f"index is {index} with {number_of_examples_used=}", flush=True)
            if number_of_examples_used >= self.dataset_size:
                break
            # use only examples with high confidence on the true answer given without context prompt
            number_of_examples_used += 1

            prompt = point[paraphraze_prompt_index]
            praphraze_prompt = point[
                paraphraze_prompt_index]  # prompt and paraphraze prompt are the same as we do not have context
            assert prompt == praphraze_prompt
            # print(f"{prompt=} {old_target=} {new_target=} {praphraze_prompt=}")
            # prompt, old_target, new_target, old_token, new_token, praphraze_prompt, final_logits,logits_on_true_answer_without_context

            mlp_norm, attantion_norm, last_token_mlp_all_layers, last_token_attention_all_layers, heads_vectors, last_token_residual_stream, last_layer_representation, lookback_ratio = norm_calculator.generate_interactive(
                prompt=prompt, paraphraze_prompt=praphraze_prompt, states_to_collect=self.states_to_collect)
            if mlp_norm:
                all_mlp_results.append(mlp_norm)
            if attantion_norm:
                all_attention_results.append(attantion_norm)
            if last_token_mlp_all_layers is not None:
                all_last_token_mlp_vectors.append(last_token_mlp_all_layers)
            if last_token_attention_all_layers is not None:
                all_last_token_attention_vectors.append(last_token_attention_all_layers)
            if heads_vectors is not None:
                heads_vectors_all_layers_all_examples.append(heads_vectors)
            if last_token_residual_stream is not None:
                all_last_token_residual_stream.append(last_token_residual_stream)
            if last_layer_representation is not None:
                all_last_layer_representations.append(last_layer_representation)
            if lookback_ratio is not None:
                all_lookback_ratio_vectors.append(lookback_ratio)
        del norm_calculator
        gc.collect()
        torch.cuda.empty_cache()
        assert number_of_examples_used == index or number_of_examples_used == self.dataset_size, f"{number_of_examples_used=} {index=}"
        print(f"{number_of_examples_used=} using {index=} examples")

        def to_array_or_none(collection):
            return np.array(collection) if len(collection) > 0 else None

        return all_mlp_results, all_attention_results, to_array_or_none(all_last_token_mlp_vectors), to_array_or_none(
            all_last_token_attention_vectors), to_array_or_none(heads_vectors_all_layers_all_examples), to_array_or_none(
            all_last_token_residual_stream), all_last_layer_representations if len(
            all_last_layer_representations) > 0 else None, to_array_or_none(all_lookback_ratio_vectors)
