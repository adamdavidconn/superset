# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

from pandas import DataFrame

from superset.utils.pandas_postprocessing import rank


def test_rank_without_group_by():
    df = DataFrame({"city": ["NYC", "LAX", "CHI"], "count": [100, 200, 300]})
    result = rank(df.copy(), metric="count")
    assert "rank" in result.columns
    assert result["rank"].tolist() == [1 / 3, 2 / 3, 1.0]


def test_rank_with_multiple_groups():
    df = DataFrame(
        {
            "airline": ["AA", "AA", "BB", "BB"],
            "city": ["NYC", "LAX", "NYC", "LAX"],
            "count": [100, 200, 150, 250],
        }
    )
    result = rank(df.copy(), metric="count", group_by="airline")
    assert "rank" in result.columns
    assert result["rank"].tolist() == [0.5, 1.0, 0.5, 1.0]


def test_rank_with_single_group():
    """Regression test for heatmap crash when filters reduce data to one group."""
    df = DataFrame(
        {
            "airline": ["AA", "AA", "AA"],
            "city": ["NYC", "LAX", "CHI"],
            "count": [100, 200, 300],
        }
    )
    result = rank(df.copy(), metric="count", group_by="airline")
    assert "rank" in result.columns
    assert result["rank"].tolist() == [1 / 3, 2 / 3, 1.0]


def test_rank_single_row():
    """Edge case: single row should rank as 1.0."""
    df = DataFrame({"airline": ["AA"], "city": ["NYC"], "count": [100]})
    result = rank(df.copy(), metric="count", group_by="airline")
    assert "rank" in result.columns
    assert result["rank"].tolist() == [1.0]
