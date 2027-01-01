"""NoticeWorker contract tests: FIFO, drain, chat-idle gate, fault tolerance."""

import threading
import unittest

from nacremancer.system_one.notice_worker import NoticeWorker


class NoticeWorkerTest(unittest.TestCase):
    def _wait(self, event: threading.Event, message: str) -> None:
        self.assertTrue(event.wait(2), message)

    def test_submit_freezes_turns_on_main_thread(self):
        seen = []
        ran = threading.Event()

        def run(job, before_lane):
            before_lane()
            seen.append(job)
            ran.set()

        worker = NoticeWorker(run)
        worker.start()
        try:
            new_turn = [{"role": "user", "content": "hi"}]
            history = [{"role": "user", "content": "older"}]
            worker.submit(
                new_turn,
                history=history,
                session_id="s1",
                turn_id=2,
                with_whom="subj_user",
            )
            new_turn.append({"role": "assistant", "content": "late"})
            new_turn[0]["content"] = "mutated"
            history[0]["content"] = "mutated"
            self._wait(ran, "job never ran")
        finally:
            worker.stop()

        self.assertEqual(seen[0].new_turn, ({"role": "user", "content": "hi"},))
        self.assertEqual(seen[0].history, ({"role": "user", "content": "older"},))
        self.assertEqual(seen[0].session_id, "s1")
        self.assertEqual(seen[0].turn_id, 2)
        self.assertEqual(seen[0].with_whom, "subj_user")

    def test_jobs_run_fifo(self):
        order: list[int] = []
        done = threading.Event()

        def run(job, before_lane):
            before_lane()
            order.append(job.new_turn[0]["content"])
            if len(order) == 3:
                done.set()

        worker = NoticeWorker(run)
        worker.start()
        try:
            for i in range(3):
                worker.submit([{"role": "user", "content": str(i)}])
            self._wait(done, "jobs never finished")
        finally:
            worker.stop()

        self.assertEqual(order, ["0", "1", "2"])

    def test_notice_waits_while_chat_is_generating(self):
        started = threading.Event()

        def run(job, before_lane):
            before_lane()
            started.set()

        worker = NoticeWorker(run)
        worker.start()
        try:
            worker.generation_started()
            worker.submit([{"role": "user", "content": "hi"}])
            self.assertFalse(started.wait(0.2), "notice ran while chat was busy")
            worker.generation_finished()
            self._wait(started, "notice never resumed after chat finished")
        finally:
            worker.stop()

    def test_stop_drains_pending_jobs_bypassing_the_gate(self):
        done = threading.Event()
        ran: list[str] = []

        def run(job, before_lane):
            before_lane()
            ran.append(job.new_turn[0]["content"])
            done.set()

        worker = NoticeWorker(run)
        worker.start()
        # Chat stays "busy"; shutdown must still drain pending notice jobs.
        worker.generation_started()
        worker.submit([{"role": "user", "content": "last"}])
        worker.stop()

        self.assertTrue(done.is_set())
        self.assertEqual(ran, ["last"])

    def test_failing_job_does_not_kill_the_worker(self):
        ran = threading.Event()

        def run(job, before_lane):
            before_lane()
            if job.new_turn[0]["content"] == "boom":
                raise RuntimeError("boom")
            ran.set()

        worker = NoticeWorker(run)
        worker.start()
        try:
            worker.submit([{"role": "user", "content": "boom"}])
            worker.submit([{"role": "user", "content": "ok"}])
            self._wait(ran, "worker died after a failing job")
        finally:
            worker.stop()

    def test_stop_before_start_is_a_noop(self):
        worker = NoticeWorker(lambda job, before_lane: None)
        worker.stop()  # must not hang or raise


if __name__ == "__main__":
    unittest.main()
