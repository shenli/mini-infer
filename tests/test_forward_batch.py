import pytest

from mini_infer.forward_batch import ForwardTask
from mini_infer.sampling import SamplingParams
from mini_infer.scheduler import Request


def make_request(output_ids=None):

    return Request(
        request_id=0,
        prompt_ids=[10, 11, 12, 13],
        output_ids=(
            output_ids
            if output_ids is not None
            else []
        ),
        sampling_params=SamplingParams(
            temperature=0,
            max_new_tokens=8,
        ),
        max_new_tokens=8,
    )


def test_full_prefill_task():

    req = make_request()

    task = ForwardTask(req, 0, 4)

    assert task.is_prefill
    assert not task.is_decode

    assert task.query_len == 4

    assert task.input_ids == [
        10, 11, 12, 13
    ]

    assert task.should_sample


def test_intermediate_prefill_task():

    req = make_request()

    task = ForwardTask(req, 0, 2)

    assert task.is_prefill

    assert task.query_len == 2

    assert task.input_ids == [10, 11]

    assert not task.should_sample


def test_final_prefill_task():

    req = make_request()

    task = ForwardTask(req, 2, 4)

    assert task.is_prefill

    assert task.input_ids == [12, 13]

    assert task.should_sample


def test_single_token_prefill_task():

    req = make_request()

    task = ForwardTask(req, 3, 4)

    assert task.query_len == 1

    assert task.is_prefill

    assert not task.is_decode

    assert task.should_sample


def test_decode_task():

    req = make_request(
        output_ids=[20, 21, 22]
    )

    task = ForwardTask.from_decode(req)

    assert task.start == 6

    assert task.end == 7

    assert task.query_len == 1

    assert task.input_ids == [22]

    assert task.is_decode

    assert not task.is_prefill

    assert task.should_sample


@pytest.mark.parametrize(
    "start,end",
    [
        (-1, 1),
        (2, 2),
        (3, 5),
        (4, 5),
    ],
)
def test_invalid_task_range(start, end):

    req = make_request()

    with pytest.raises(ValueError):
        ForwardTask(req, start, end)


def test_decode_without_output():

    req = make_request()

    with pytest.raises(ValueError):
        ForwardTask.from_decode(req)