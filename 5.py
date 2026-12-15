
// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract StudentData {

    // Structure
    struct Student {
        uint rollNo;
        string name;
        uint marks;
    }

    // Array
    Student[] public students;

    // Function to add student
    function addStudent(
        uint _rollNo,
        string memory _name,
        uint _marks
    ) public {
        students.push(
            Student(_rollNo, _name, _marks)
        );
    }

    // Function to get student details
    function getStudent(uint index)
        public view
        returns (uint, string memory, uint)
    {
        Student memory s = students[index];

        return (s.rollNo, s.name, s.marks);
    }

    // Function to get total students
    function getCount() public view returns (uint) {
        return students.length;
    }

    // Receive function
    receive() external payable {
    }

    // Fallback function
    fallback() external payable {
    }
}
