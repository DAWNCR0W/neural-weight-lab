/* Authored protocol examples; demo results do not establish independent capabilities. */
window.NWLExamples = {
  "multipleChoice": {
    "name": "Authored demonstration of candidate scoring",
    "description": "Small examples authored for this project. They are not an external benchmark or independent test of the demo model, whose disclosed training corpus overlaps these questions.",
    "examples": [
      {
        "id": "demo-greeting",
        "prompt": "hello",
        "choices": [
          " world",
          " blue",
          " morning"
        ],
        "answer": 0,
        "group": "greeting",
        "split": "holdout"
      },
      {
        "id": "demo-morning",
        "prompt": "good",
        "choices": [
          " world",
          " morning",
          " blue"
        ],
        "answer": 1,
        "group": "greeting",
        "split": "holdout"
      },
      {
        "id": "demo-sum",
        "prompt": "1 + 1 =",
        "choices": [
          " 1",
          " 2",
          " 3"
        ],
        "answer": 1,
        "group": "arithmetic",
        "split": "holdout"
      }
    ]
  },
  "campaign": {
    "schema": "nwl-edit-campaign-v1",
    "name": "Two measured demo edits",
    "preserve_examples": [
      {
        "prompt": "the sky is",
        "target": " blue",
        "group": "preserve"
      }
    ],
    "audit_examples": [
      {
        "prompt": "welcome",
        "target": " friend",
        "group": "audit"
      },
      {
        "prompt": "the",
        "target": " sky",
        "group": "audit"
      }
    ],
    "max_cumulative_preserve_drop": 0.1,
    "max_previous_target_drop": 0.1,
    "max_audit_drop": 0.1,
    "protect_previous_targets": true,
    "steps": [
      {
        "id": "greeting-blue",
        "tensor": "head.weight",
        "target_examples": [
          {
            "prompt": "hello",
            "target": " blue",
            "group": "first-target"
          }
        ],
        "holdout_examples": [
          {
            "prompt": "1 + 1 =",
            "target": " 2",
            "group": "first-gate"
          }
        ],
        "step_size": 0.01,
        "max_parameters": 64,
        "max_preserve_drop": 0.05,
        "max_holdout_drop": 0.05,
        "max_backtracks": 2
      },
      {
        "id": "greeting-world",
        "tensor": "head.weight",
        "target_examples": [
          {
            "prompt": "good",
            "target": " world",
            "group": "second-target"
          }
        ],
        "holdout_examples": [
          {
            "prompt": "2 + 2 =",
            "target": " 4",
            "group": "second-gate"
          }
        ],
        "step_size": 0.01,
        "max_parameters": 64,
        "max_preserve_drop": 0.05,
        "max_holdout_drop": 0.05,
        "max_backtracks": 2
      }
    ]
  },
  "replication": {
    "schema": "nwl-replication-plan-v1",
    "name": "Two fixed demo tensor conditions",
    "cells": [
      {
        "id": "weight",
        "selection_seed": 1729,
        "campaign": {
          "schema": "nwl-edit-campaign-v1",
          "name": "Demo weight condition",
          "preserve_examples": [
            {
              "prompt": "the sky is",
              "target": " blue",
              "group": "preserve"
            }
          ],
          "audit_examples": [
            {
              "prompt": "welcome",
              "target": " friend",
              "group": "audit"
            },
            {
              "prompt": "the",
              "target": " sky",
              "group": "audit"
            }
          ],
          "max_cumulative_preserve_drop": 0.1,
          "max_previous_target_drop": 0.1,
          "max_audit_drop": 0.1,
          "protect_previous_targets": true,
          "steps": [
            {
              "id": "greeting-blue",
              "tensor": "head.weight",
              "target_examples": [
                {
                  "prompt": "hello",
                  "target": " blue",
                  "group": "first-target"
                }
              ],
              "holdout_examples": [
                {
                  "prompt": "1 + 1 =",
                  "target": " 2",
                  "group": "first-gate"
                }
              ],
              "step_size": 0.01,
              "max_parameters": 64,
              "max_preserve_drop": 0.05,
              "max_holdout_drop": 0.05,
              "max_backtracks": 2
            },
            {
              "id": "greeting-world",
              "tensor": "head.weight",
              "target_examples": [
                {
                  "prompt": "good",
                  "target": " world",
                  "group": "second-target"
                }
              ],
              "holdout_examples": [
                {
                  "prompt": "2 + 2 =",
                  "target": " 4",
                  "group": "second-gate"
                }
              ],
              "step_size": 0.01,
              "max_parameters": 64,
              "max_preserve_drop": 0.05,
              "max_holdout_drop": 0.05,
              "max_backtracks": 2
            }
          ]
        }
      },
      {
        "id": "bias",
        "selection_seed": 2718,
        "campaign": {
          "schema": "nwl-edit-campaign-v1",
          "name": "Demo bias condition",
          "preserve_examples": [
            {
              "prompt": "the sky is",
              "target": " blue",
              "group": "preserve"
            }
          ],
          "audit_examples": [
            {
              "prompt": "welcome",
              "target": " friend",
              "group": "audit"
            },
            {
              "prompt": "the",
              "target": " sky",
              "group": "audit"
            }
          ],
          "max_cumulative_preserve_drop": 0.1,
          "max_previous_target_drop": 0.1,
          "max_audit_drop": 0.1,
          "protect_previous_targets": true,
          "steps": [
            {
              "id": "greeting-blue",
              "tensor": "head.bias",
              "target_examples": [
                {
                  "prompt": "hello",
                  "target": " blue",
                  "group": "first-target"
                }
              ],
              "holdout_examples": [
                {
                  "prompt": "1 + 1 =",
                  "target": " 2",
                  "group": "first-gate"
                }
              ],
              "step_size": 0.01,
              "max_parameters": 64,
              "max_preserve_drop": 0.05,
              "max_holdout_drop": 0.05,
              "max_backtracks": 2
            },
            {
              "id": "greeting-world",
              "tensor": "head.bias",
              "target_examples": [
                {
                  "prompt": "good",
                  "target": " world",
                  "group": "second-target"
                }
              ],
              "holdout_examples": [
                {
                  "prompt": "2 + 2 =",
                  "target": " 4",
                  "group": "second-gate"
                }
              ],
              "step_size": 0.01,
              "max_parameters": 64,
              "max_preserve_drop": 0.05,
              "max_holdout_drop": 0.05,
              "max_backtracks": 2
            }
          ]
        }
      }
    ],
    "evaluation_dataset": {
      "schema": "nwl-multiple-choice-dataset-v1",
      "name": "Authored mechanics-only demo holdout",
      "examples": [
        {
          "id": "demo-a",
          "prompt": "hello there",
          "choices": [
            " blue",
            " world"
          ],
          "answer": 0,
          "group": "authored-demo",
          "split": "holdout"
        },
        {
          "id": "demo-b",
          "prompt": "good morning",
          "choices": [
            " friend",
            " sky"
          ],
          "answer": 1,
          "group": "authored-demo",
          "split": "holdout"
        }
      ]
    },
    "normalization": "sum",
    "bootstrap_samples": 1000,
    "bootstrap_seed": 1729
  },
  "semantic": [
    {
      "id": "discovery-greeting-1",
      "prompt": "welcome",
      "target": " world",
      "preserve_target": " friend",
      "label": 1,
      "split": "discovery"
    },
    {
      "id": "discovery-greeting-2",
      "prompt": "hi",
      "target": " world",
      "preserve_target": " friend",
      "label": 1,
      "split": "discovery"
    },
    {
      "id": "discovery-arithmetic-1",
      "prompt": "3 + 3 =",
      "target": " 6",
      "preserve_target": " 2",
      "label": 0,
      "split": "discovery"
    },
    {
      "id": "discovery-arithmetic-2",
      "prompt": "4 + 4 =",
      "target": " 8",
      "preserve_target": " 4",
      "label": 0,
      "split": "discovery"
    },
    {
      "id": "holdout-greeting-1",
      "prompt": "hello friend",
      "target": " world",
      "preserve_target": " friend",
      "label": 1,
      "split": "holdout"
    },
    {
      "id": "holdout-greeting-2",
      "prompt": "good day",
      "target": " world",
      "preserve_target": " friend",
      "label": 1,
      "split": "holdout"
    },
    {
      "id": "holdout-arithmetic-1",
      "prompt": "5 + 5 =",
      "target": " 10",
      "preserve_target": " 4",
      "label": 0,
      "split": "holdout"
    },
    {
      "id": "holdout-arithmetic-2",
      "prompt": "6 + 6 =",
      "target": " 12",
      "preserve_target": " 2",
      "label": 0,
      "split": "holdout"
    }
  ]
};
