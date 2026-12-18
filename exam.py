import json
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError, asdict, dataclass
from pathlib import Path
from typing import Protocol
from unittest.mock import patch

@dataclass(frozen=True)
class Drug:
    id: int
    name: str
    quantity: int

    def __post_init__(self) -> None:
        if type(self.id) is not int or self.id <= 0:
            raise ValueError('Drug ID must be a positive integer')
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError('Drug name must be a non-empty string')
        if type(self.quantity) is not int or self.quantity < 0:
            raise ValueError('Quantity must be a non-negative integer')

class DrugRepository(Protocol):
    def get(self, drug_id: int) -> Drug | None: ...
    def get_all(self) -> list[Drug]: ...
    def save(self, drug: Drug) -> None: ...
    def delete(self, drug_id: int) -> None: ...

class InMemoryRepository:
    def __init__(self):
        self._data: dict[int, Drug] = {}

    def get(self, drug_id: int) -> Drug | None:
        return self._data.get(drug_id)

    def get_all(self) -> list[Drug]:
        return list(self._data.values())

    def save(self, drug: Drug) -> None:
        self._data[drug.id] = drug

    def delete(self, drug_id: int) -> None:
        self._data.pop(drug_id, None)

class FileRepository:
    def __init__(self, filename: str | Path):
        self.path = Path(filename)

    def _read(self) -> dict[int, Drug]:
        try:
            with self.path.open('r', encoding='utf-8') as file:
                rows = json.load(file)
        except FileNotFoundError:
            return {}
        if not isinstance(rows, list):
            raise ValueError('Catalog must contain a JSON array')
        data: dict[int, Drug] = {}
        for row in rows:
            if not isinstance(row, dict) or set(row) != {'id', 'name', 'quantity'}:
                raise ValueError('Invalid catalog record')
            drug = Drug(**row)
            if drug.id in data:
                raise ValueError('Duplicate drug ID in catalog file')
            data[drug.id] = drug
        return data

    def _write(self, data: dict[int, Drug]) -> None:
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=self.path.parent,
                delete=False
            ) as file:
                temp_path = Path(file.name)
                json.dump([asdict(drug) for drug in data.values()],
                          file, ensure_ascii=False, indent=4)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, self.path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def get(self, drug_id: int) -> Drug | None:
        return self._read().get(drug_id)

    def get_all(self) -> list[Drug]:
        return list(self._read().values())

    def save(self, drug: Drug) -> None:
        data = self._read()
        data[drug.id] = drug
        self._write(data)

    def delete(self, drug_id: int) -> None:
        data = self._read()
        if drug_id in data:
            del data[drug_id]
            self._write(data)

class CatalogService:
    def __init__(self, repository: DrugRepository):
        self.repository = repository

    def add_drug(self, drug: Drug) -> None:
        if self.repository.get(drug.id) is not None:
            raise ValueError('Drug ID already exists')
        self.repository.save(drug)

    def update_drug(self, drug: Drug) -> None:
        if self.repository.get(drug.id) is None:
            raise ValueError('Drug ID does not exist')
        self.repository.save(drug)

    def get_drug(self, drug_id: int) -> Drug | None:
        return self.repository.get(drug_id)

    def list_drugs(self) -> list[Drug]:
        return self.repository.get_all()

    def remove_drug(self, drug_id: int) -> None:
        self.repository.delete(drug_id)

class TestInMemoryRepository(unittest.TestCase):
    def setUp(self):
        self.repo = InMemoryRepository()
        self.drug = Drug(1, 'Paracetamol', 20)

    def test_empty(self):
        self.assertEqual(self.repo.get_all(), [])
        self.assertIsNone(self.repo.get(1))

    def test_save_and_get(self):
        self.repo.save(self.drug)
        self.assertEqual(self.repo.get(1), self.drug)

    def test_get_all(self):
        other = Drug(2, 'Ibuprofen', 15)
        self.repo.save(self.drug)
        self.repo.save(other)
        self.assertEqual(self.repo.get_all(), [self.drug, other])

    def test_update(self):
        self.repo.save(self.drug)
        updated = Drug(1, 'Paracetamol', 30)
        self.repo.save(updated)
        self.assertEqual(self.repo.get_all(), [updated])

    def test_delete(self):
        self.repo.save(self.drug)
        self.repo.delete(1)
        self.repo.delete(999)
        self.assertIsNone(self.repo.get(1))
        self.assertEqual(self.repo.get_all(), [])

    def test_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            self.drug.quantity = 99

    def test_service(self):
        service = CatalogService(self.repo)
        service.add_drug(self.drug)
        self.assertEqual(service.get_drug(1), self.drug)
        with self.assertRaises(ValueError):
            service.add_drug(self.drug)
        with self.assertRaises(ValueError):
            service.add_drug(Drug(2, 'Ibuprofen', -5))
        service.remove_drug(1)
        self.assertEqual(service.list_drugs(), [])


    def test_invalid_model_values(self):
        invalid = [
            (0, 'Drug', 1), (-1, 'Drug', 1), (True, 'Drug', 1),
            (1.5, 'Drug', 1), ('1', 'Drug', 1), (1, '   ', 1),
            (1, None, 1), (1, 'Drug', -1), (1, 'Drug', 1.5),
            (1, 'Drug', True), (1, 'Drug', '2'),
        ]
        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    Drug(*values)
        self.assertEqual(Drug(1, 'Drug', 0).quantity, 0)

    def test_service_update(self):
        service = CatalogService(self.repo)
        with self.assertRaises(ValueError):
            service.update_drug(self.drug)
        service.add_drug(self.drug)
        updated = Drug(1, 'Paracetamol', 0)
        service.update_drug(updated)
        self.assertEqual(service.list_drugs(), [updated])

    def test_list_is_independent(self):
        self.repo.save(self.drug)
        result = self.repo.get_all()
        result.clear()
        self.assertEqual(self.repo.get_all(), [self.drug])


class TestFileRepository(unittest.TestCase):
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'catalog.json'
            repo = FileRepository(str(path))
            drug = Drug(1, 'Парацетамол', 20)
            repo.save(drug)
            self.assertEqual(FileRepository(str(path)).get(1), drug)
            repo.delete(1)
            self.assertEqual(repo.get_all(), [])

    def test_failed_write_preserves_original(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'catalog.json'
            repo = FileRepository(str(path))
            drug = Drug(1, 'Paracetamol', 20)
            repo.save(drug)
            original = path.read_bytes()
            with patch('os.replace', side_effect=OSError('Write failed')):
                with self.assertRaises(OSError):
                    repo.save(Drug(2, 'Ibuprofen', 15))
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(repo.get_all(), [drug])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_partial_write_preserves_original(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'catalog.json'
            repo = FileRepository(path)
            drug = Drug(1, 'Paracetamol', 20)
            repo.save(drug)
            original = path.read_bytes()

            def failed_dump(data, file, **kwargs):
                file.write('[{')
                raise OSError('Disk write failed')

            with patch('json.dump', side_effect=failed_dump):
                with self.assertRaises(OSError):
                    repo.save(Drug(2, 'Ibuprofen', 15))
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(repo.get_all(), [drug])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_corrupt_catalog_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'catalog.json'
            repo = FileRepository(path)
            invalid_contents = [
                '[{', '{}', '[null]', '[{"id": 1}]',
                '[{"id": 1, "name": "Drug", "quantity": -1}]',
                '[{"id": 1, "name": "A", "quantity": 1},'
                '{"id": 1, "name": "B", "quantity": 2}]',
            ]
            for content in invalid_contents:
                with self.subTest(content=content):
                    path.write_text(content, encoding='utf-8')
                    with self.assertRaises(ValueError):
                        repo.save(Drug(2, 'Ibuprofen', 15))
                    self.assertEqual(path.read_text(encoding='utf-8'), content)

    def test_same_service_with_file_repository(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'catalog.json'
            service = CatalogService(FileRepository(path))
            self.assertEqual(service.list_drugs(), [])
            drug = Drug(1, 'Парацетамол', 20)
            service.add_drug(drug)
            with self.assertRaises(ValueError):
                service.add_drug(drug)
            updated = Drug(1, 'Парацетамол', 0)
            service.update_drug(updated)
            self.assertEqual(FileRepository(path).get(1), updated)
            service.remove_drug(1)
            self.assertEqual(service.list_drugs(), [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
